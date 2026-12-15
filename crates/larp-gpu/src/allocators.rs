//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! Under Wine, vkd3d-proton retains command buffers across resets. RADV
//! can keep each buffer's peak allocation in VRAM. Over a long session,
//! heavy lists eventually grow every allocator in the pool. Release an
//! idle allocator after [`RETIRE_AFTER_WINE`] resets to return that memory,
//! at most once per frame. Native Windows keeps allocators indefinitely.
//! `LARP_ALLOCATOR_RESETS` overrides either default, with zero disabling
//! retirement.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and kept for the next
//! thread that needs one. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.

use std::cell::RefCell;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: direct lists, copy queue lists, and compute queue lists.
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 3] = [
    D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_COMPUTE,
];

/// Max idle reset allocators retained per kind on Wine/Proton.
///
/// On NVIDIA + vkd3d-proton, every simultaneously live VkCommandBuffer inside an
/// allocator's VkCommandPool consumes ~100 KiB of driver-private pushbuffer VRAM
/// uncounted by DXGI and retained permanently by the driver's high-water pool.
/// Bounding the free pool prevents burst allocators (e.g. world-load spikes) from
/// staying alive and later accumulating 20-40 VkCommandBuffers each.
const DEFAULT_MAX_FREE_WINE: [usize; 3] = [32, 4, 4];
const MIN_WARM_FREE: [usize; 3] = [8, 1, 1];
const IDLE_TRIM_FRAMES: u64 = 120;

fn resolve_max_free(kind: usize, asked: Option<usize>, on_wine: bool) -> usize {
    match asked {
        Some(0) => usize::MAX,
        Some(n) => if kind == DIRECT { n } else { n.min(DEFAULT_MAX_FREE_WINE[kind]).max(1) },
        None => {
            if on_wine {
                DEFAULT_MAX_FREE_WINE[kind]
            } else {
                usize::MAX
            }
        }
    }
}

fn max_free_for(kind: usize) -> usize {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    let asked = *OVERRIDE.get_or_init(|| {
        std::env::var("LARP_MAX_FREE_ALLOCATORS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
    });
    resolve_max_free(kind, asked, crate::host::on_wine())
}

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    /// An exclusive native recording. Check busy allocators without
    /// acquiring their lease-state locks.
    recording: AtomicBool,
    /// Its resets since it was made ([`retire_after`]).
    resets: AtomicU32,
    /// Highest number of command lists opened on this allocator between resets.
    /// Approximates the VkCommandBuffer count retained in its VkCommandPool.
    peak_opens: AtomicU32,
    /// Last presented frame in which a list was opened on this allocator.
    last_frame: AtomicU64,
    state: Mutex<State>,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// Lists opened on this allocator since its last reset.
    opens: u32,
    /// In a thread's allocators for the frame ([`Taken`]): lists may still
    /// be opened on it.
    taken: bool,
    /// The last frame a list was opened on it, for the counts.
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
        let peak = u64::from(*self.peak_opens.get_mut());
        if peak > 0 {
            LIVE_CMDBUFS.fetch_sub(peak, Relaxed);
        }
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            self.pooled.recording.store(false, Release);
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            self.pooled.recording.store(false, Release);
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Allocators reset, with no list recorded from them, by kind.
static FREE: Mutex<[Vec<Arc<Pooled>>; 3]> = Mutex::new([Vec::new(), Vec::new(), Vec::new()]);

/// About fifteen seconds for an allocator reset every frame at 40 FPS.
const RETIRE_AFTER_WINE: u32 = 600;

fn retirement_limit(asked: Option<&str>, wine: bool) -> u32 {
    asked.and_then(|s| s.trim().parse().ok()).unwrap_or(if wine { RETIRE_AFTER_WINE } else { 0 })
}

/// A zero limit disables retirement.
fn retire_after() -> u32 {
    static AFTER: OnceLock<u32> = OnceLock::new();
    *AFTER.get_or_init(|| {
        let asked = std::env::var("LARP_ALLOCATOR_RESETS").ok();
        let after = retirement_limit(asked.as_deref(), crate::host::on_wine());
        if after != 0 {
            tracing::info!(
                "command allocators: each is released after {after} resets, one a frame at most, so the host driver \
                 gives back the command buffers it keeps for it (LARP_ALLOCATOR_RESETS; 0 keeps them for good)"
            );
        }
        after
    })
}

/// The frame an allocator was last retired in: one a frame at most, so the
/// release of its command buffers is no hitch.
static RETIRED_AT: AtomicU64 = AtomicU64::new(u64::MAX);

fn claim_retirement(last: &AtomicU64, frame: u64) -> bool {
    // A delayed thread with an older frame must not reopen the current one.
    last.fetch_update(Relaxed, Relaxed, |prev| (prev == u64::MAX || prev < frame).then_some(frame)).is_ok()
}

/// Whether `pooled`, with no lease and no thread, is to be released now
/// rather than reset and kept.
fn retires(pooled: &Pooled) -> bool {
    let after = retire_after();
    if after == 0 {
        return false;
    }
    // Only free() can reach this allocator here. A due allocator that
    // misses this frame's slot stays due without growing the counter.
    let resets = pooled.resets.load(Relaxed);
    if resets < after {
        pooled.resets.store(resets + 1, Relaxed);
        return false;
    }
    claim_retirement(&RETIRED_AT, crate::queue::presented())
}

/// Resets an allocator no lease and no thread holds and keeps it for reuse
/// up to [`max_free_for`], or lets it go where due ([`retires`]), dropping
/// excess burst allocators immediately so they cannot linger in `FREE` and
/// inflate driver-private command pools.
fn free(pooled: Arc<Pooled>) {
    if retires(&pooled) {
        // Every list recorded from it has landed (no lease is out), which is
        // all D3D12 asks before an allocator's release. The last reference
        // goes with `pooled` here or with the lease that called.
        COUNTS[RETIRED].fetch_add(1, Relaxed);
        return;
    }
    let kind = pooled.kind;
    let cap = max_free_for(kind);
    if FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].len() >= cap {
        DROPPED_EXCESS.fetch_add(1, Relaxed);
        drop(pooled);
        return;
    }
    lock(&pooled).opens = 0;
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
    let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
    if free[kind].len() >= cap {
        drop(free);
        DROPPED_EXCESS.fetch_add(1, Relaxed);
        drop(pooled);
        return;
    }
    free[kind].push(pooled);
}

/// Releases reset allocators in `FREE` that have been unused for at least
/// [`IDLE_TRIM_FRAMES`], while keeping [`MIN_WARM_FREE`] warm allocators per
/// kind so steady-state frames do not allocate.
pub(crate) fn trim_idle() {
    trim_idle_at(crate::queue::presented());
}

fn trim_idle_at(now: u64) {
    let mut retired = Vec::new();
    {
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        for (kind, pool) in free.iter_mut().enumerate() {
            let min_warm = MIN_WARM_FREE[kind];
            if pool.len() <= min_warm {
                continue;
            }
            let mut kept = Vec::with_capacity(pool.len());
            let mut remaining = pool.len();
            for item in pool.drain(..) {
                let idle = now.saturating_sub(item.last_frame.load(Relaxed)) >= IDLE_TRIM_FRAMES;
                if idle && remaining > min_warm {
                    retired.push(item);
                    remaining -= 1;
                } else {
                    kept.push(item);
                }
            }
            *pool = kept;
        }
    }
    if !retired.is_empty() {
        IDLE_RELEASED.fetch_add(retired.len() as u64, Relaxed);
        drop(retired);
    }
}

/// A thread's allocators for the frame, by kind.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 3],
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retirement_defaults_to_wine_and_respects_explicit_limits() {
        assert_eq!(retirement_limit(None, false), 0);
        assert_eq!(retirement_limit(None, true), 600);
        assert_eq!(retirement_limit(Some(" 0 "), true), 0);
        assert_eq!(retirement_limit(Some("12"), false), 12);
        assert_eq!(retirement_limit(Some("invalid"), true), 600);
    }

    #[test]
    fn retirement_allows_one_release_per_frame_even_with_late_callers() {
        let last = AtomicU64::new(u64::MAX);
        assert!(claim_retirement(&last, 0));
        assert!(!claim_retirement(&last, 0));
        assert!(claim_retirement(&last, 2));
        assert!(!claim_retirement(&last, 1));
        assert!(!claim_retirement(&last, 2));
        assert!(claim_retirement(&last, 3));
    }

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut released = Vec::new();

        drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

        assert_eq!(released, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }

    #[test]
    fn wine_free_allocator_cap_bounds_burst_pools_and_honors_override() {
        assert_eq!(resolve_max_free(DIRECT, None, true), DEFAULT_MAX_FREE_WINE[DIRECT]);
        assert_eq!(resolve_max_free(COPY, None, true), DEFAULT_MAX_FREE_WINE[COPY]);
        assert_eq!(resolve_max_free(COMPUTE, None, true), DEFAULT_MAX_FREE_WINE[COMPUTE]);
        assert_eq!(resolve_max_free(DIRECT, None, false), usize::MAX);
        assert_eq!(resolve_max_free(DIRECT, Some(0), true), usize::MAX);
        assert_eq!(resolve_max_free(DIRECT, Some(16), true), 16);
        assert_eq!(resolve_max_free(COPY, Some(16), true), DEFAULT_MAX_FREE_WINE[COPY]);
        assert_eq!(resolve_max_free(COPY, Some(2), true), 2);
    }
}

#[cfg(test)]
mod repro {
    use super::*;
    use std::time::Duration;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    fn make_uav_buf(device: &ID3D12Device, size: u64) -> ID3D12Resource {
        let mut res: Option<ID3D12Resource> = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: size,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut res,
                )
                .unwrap();
        }
        res.unwrap()
    }

    fn make_compute_pso(device: &ID3D12Device) -> (ID3D12RootSignature, ID3D12PipelineState) {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let hlsl = "RWByteAddressBuffer dst : register(u0); [numthreads(1,1,1)] void main(uint3 id : SV_DispatchThreadID) { dst.Store(0, id.x); }";
        let mut code: Option<ID3DBlob> = None;
        unsafe {
            D3DCompile(
                hlsl.as_ptr().cast(),
                hlsl.len(),
                windows::core::s!("cs"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )
            .unwrap();
            let code = code.unwrap();
            let param = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                },
            };
            let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: 1,
                pParameters: &param,
                ..Default::default()
            };
            let mut rs_blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, None).unwrap();
            let rs_blob = rs_blob.unwrap();
            let root: ID3D12RootSignature = device
                .CreateRootSignature(
                    0,
                    std::slice::from_raw_parts(rs_blob.GetBufferPointer().cast::<u8>(), rs_blob.GetBufferSize()),
                )
                .unwrap();
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.GetBufferPointer(),
                        BytecodeLength: code.GetBufferSize(),
                    },
                    ..Default::default()
                })
                .unwrap();
            (root, pso)
        }
    }

    fn record_dispatch(list: &ID3D12GraphicsCommandList, root: &ID3D12RootSignature, pso: &ID3D12PipelineState, uav_va: u64) {
        unsafe {
            list.SetComputeRootSignature(root);
            list.SetPipelineState(pso);
            list.SetComputeRootUnorderedAccessView(0, uav_va);
            for _ in 0..200 {
                list.Dispatch(1, 1, 1);
            }
        }
    }

    fn emit_sample(phase: &str) {
        std::thread::sleep(Duration::from_millis(120));
        let f = crate::cardmem::fresh_figures().expect("fresh DXGI figures");
        println!(
            "REPRO_SAMPLE phase={phase} dxgi_used_mb={} dxgi_budget_mb={} system_budget_mb={} \
             system_drop_mb={} driver_reserve_mb={} target_mb={} alive={} peak={} created={} \
             cmdbufs={} cmdbufs_peak={} dropped_excess={} idle_released={}",
            f.used >> 20,
            f.budget >> 20,
            f.system >> 20,
            crate::cardmem::system_drop_bytes() >> 20,
            crate::cardmem::driver_reserve_bytes() >> 20,
            f.target() >> 20,
            alive(),
            peak(),
            created_total(),
            live_cmdbufs(),
            peak_cmdbufs(),
            dropped_excess(),
            idle_released(),
        );
        std::thread::sleep(Duration::from_millis(320));
    }

    fn wait_queue(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, event: windows::Win32::Foundation::HANDLE, val: &mut u64) {
        *val += 1;
        unsafe {
            queue.Signal(fence, *val).unwrap();
            if fence.GetCompletedValue() < *val {
                fence.SetEventOnCompletion(*val, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            }
        }
    }

    fn flush_tls_taken(device: &ID3D12Device, list: &ID3D12GraphicsCommandList) {
        // Opening one list after advancing `presented()` triggers `Taken::let_go()` on this thread.
        let lease = open(DIRECT, list).unwrap();
        unsafe { list.Close().unwrap() };
        lease.closed();
        drop(lease);
        let _ = device;
    }

    /// Fast hardware GPU regression test for the NVIDIA + vkd3d-proton command
    /// allocator pool VRAM gap blowup.
    ///
    /// Simulates:
    /// 1. World-load concurrency burst (~180 simultaneous command lists)
    /// 2. 10 rounds of steady heavy frames (20 sequential lists/allocator across 20 allocators)
    ///    interleaved with lightweight 160-list streaming bursts that rotate LIFO `FREE`
    /// 3. Idle trim + DXGI `system_drop_mb` / `target_mb` verification
    ///
    /// Run via `~/Games-trial-control/vodka-vram-repro` under `LARP_MAX_FREE_ALLOCATORS=0`
    /// (historical unbounded pool) vs default bounded pool.
    #[test]
    #[ignore = "hardware GPU regression test invoked by vodka-vram-repro"]
    fn command_pool_gap_repro() {
        crate::cardmem::ask(Some(12288 << 20));
        let host = crate::host::host().expect("D3D12 host");
        let device = &host.device;
        let queue: ID3D12CommandQueue = unsafe {
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap()
        };
        let queue = &queue;
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        let event = unsafe { CreateEventW(None, false, false, None).unwrap() };
        let mut fence_val = 0u64;

        let uav_buf = make_uav_buf(device, 64 << 10);
        let uav_va = unsafe { uav_buf.GetGPUVirtualAddress() };
        let (root, pso) = make_compute_pso(device);
        let flush_list = closed_list(DIRECT, device).unwrap();
        let heavy_lists: Vec<ID3D12GraphicsCommandList> =
            (0..20).map(|_| closed_list(DIRECT, device).unwrap()).collect();
        let burst_lists: Vec<ID3D12GraphicsCommandList> =
            (0..160).map(|_| closed_list(DIRECT, device).unwrap()).collect();

        emit_sample("init");

        // Phase 1: World-load burst (180 simultaneous open command lists -> 180 allocators).
        crate::queue::advance_presented_for_test(1);
        {
            let mut leases = Vec::with_capacity(180);
            let mut exec: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(180);
            for list in heavy_lists.iter().chain(burst_lists.iter()) {
                let lease = open(DIRECT, list).unwrap();
                record_dispatch(list, &root, &pso, uav_va);
                leases.push(lease);
            }
            for (list, lease) in heavy_lists.iter().chain(burst_lists.iter()).zip(leases.iter()) {
                unsafe { list.Close().unwrap() };
                lease.closed();
                exec.push(Some(list.cast().unwrap()));
            }
            unsafe { queue.ExecuteCommandLists(&exec) };
            wait_queue(queue, &fence, event, &mut fence_val);
            crate::queue::advance_presented_for_test(1);
            drop(leases);
            flush_tls_taken(device, &flush_list);
        }
        emit_sample("after_burst");

        // Phase 2: 10 gameplay rounds. Each round records 20 heavy allocators (20 sequential
        // Compute Dispatch lists each, synchronized with a Barrier so all 20 run concurrently)
        // followed by a 160-list lightweight streaming burst. Under an unbounded LIFO FREE
        // pool, the lightweight burst buries the warm heavy allocators so the next round pops
        // 20 fresh allocators and inflates them too, pumping all 180 allocators to 20
        // VkCommandBuffers each (~3,600 total = +360 MiB uncounted NVIDIA VRAM).
        // Under the bounded pool, excess burst allocators drop immediately.
        let rounds = std::env::var("REPRO_ROUNDS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(10);
        for r in 1..=rounds {
            crate::queue::advance_presented_for_test(1);
            let mut heavy_leases = Vec::with_capacity(20 * 20);
            let mut burst_leases = Vec::with_capacity(160);
            let mut exec: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(20 * 20 + 160);

            let barrier = std::sync::Barrier::new(20);
            let heavy_res: Vec<Vec<(Lease, ID3D12GraphicsCommandList)>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(20);
                for _ in 0..20 {
                    let root_ref = &root;
                    let pso_ref = &pso;
                    let barrier_ref = &barrier;
                    handles.push(s.spawn(move || {
                        let mut tl_items = Vec::with_capacity(20);
                        for _ in 0..20 {
                            let list = closed_list(DIRECT, device).unwrap();
                            let lease = open(DIRECT, &list).unwrap();
                            record_dispatch(&list, root_ref, pso_ref, uav_va);
                            unsafe { list.Close().unwrap() };
                            lease.closed();
                            tl_items.push((lease, list));
                        }
                        // Hold all 20 worker threads' allocators concurrently before any thread
                        // exits and returns its allocator to FREE.
                        barrier_ref.wait();
                        tl_items
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut heavy_list_guards = Vec::with_capacity(20 * 20);
            for v in heavy_res {
                for (lease, list) in v {
                    exec.push(Some(list.cast().unwrap()));
                    heavy_leases.push(lease);
                    heavy_list_guards.push(list);
                }
            }

            // Concurrently, a varying lightweight streaming burst opens 1 list per allocator
            // (matching varying world-cell streaming concurrency across gameplay frames).
            let burst_n = 160 - 20 * ((r - 1) % 8);
            for list in &burst_lists[..burst_n] {
                let lease = open(DIRECT, list).unwrap();
                record_dispatch(list, &root, &pso, uav_va);
                burst_leases.push(lease);
            }
            for (list, lease) in burst_lists[..burst_n].iter().zip(burst_leases.iter()) {
                unsafe { list.Close().unwrap() };
                lease.closed();
                exec.push(Some(list.cast().unwrap()));
            }
            unsafe { queue.ExecuteCommandLists(&exec) };
            wait_queue(queue, &fence, event, &mut fence_val);

            // Advance frame and release heavy allocators FIRST, then burst allocators
            // (matching render-frame completion followed by async streaming burst completion).
            crate::queue::advance_presented_for_test(1);
            drop(heavy_leases);
            drop(heavy_list_guards);
            drop(burst_leases);
            flush_tls_taken(device, &flush_list);

            if r == 3 || r == 6 || r == rounds {
                emit_sample(&format!("round_{r}"));
            }
        }

        // Phase 3: Advance 150 frames and trim idle allocators.
        crate::queue::advance_presented_for_test(150);
        trim_idle();
        emit_sample("idle");
        unsafe { device.GetDeviceRemovedReason().unwrap() };
    }
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for kind in &mut self.by_kind {
            drain_preserving_capacity(kind, |pooled| {
                let mut state = lock(&pooled);
                state.taken = false;
                if state.leases == 0 {
                    drop(state);
                    free(pooled);
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const { RefCell::new(Taken { frame: 0, by_kind: [Vec::new(), Vec::new(), Vec::new()] }) };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = taken.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            let found = taken.by_kind[kind].iter().rev().find(|p| claim(p, frame)).cloned();
            match found {
                Some(p) => Ok(p),
                None => {
                    let p = take(kind, true)?;
                    claim(&p, frame);
                    taken.by_kind[kind].push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // The thread is ending: one allocator for this list alone.
            let p = take(kind, false)?;
            claim(&p, frame);
            Ok(p)
        })?;
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    if pooled.recording.load(Relaxed) || pooled.recording.swap(true, Acquire) {
        return false;
    }
    let mut state = lock(pooled);
    state.leases += 1;
    state.opens += 1;
    let opens = state.opens;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    pooled.last_frame.store(frame, Relaxed);
    let prev_peak = pooled.peak_opens.load(Relaxed);
    if opens > prev_peak {
        pooled.peak_opens.store(opens, Relaxed);
        let delta = u64::from(opens - prev_peak);
        let live = LIVE_CMDBUFS.fetch_add(delta, Relaxed) + delta;
        PEAK_CMDBUFS.fetch_max(live, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept or made, taken by a thread (`taken`)
/// or by one list alone.
fn take(kind: usize, taken: bool) -> windows::core::Result<Arc<Pooled>> {
    let kept = FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].pop();
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            crate::made::at(if kind == COPY { "copy command allocator" } else { "command allocator" }, 0);
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            let alive = COUNTS[ALIVE].fetch_add(1, Relaxed) + 1;
            PEAK_ALIVE.fetch_max(alive, Relaxed);
            CREATED_TOTAL.fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind,
                recording: AtomicBool::new(false),
                resets: AtomicU32::new(0),
                peak_opens: AtomicU32::new(0),
                last_frame: AtomicU64::new(crate::queue::presented()),
                state: Mutex::default(),
            })
        }
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
const RETIRED: usize = 5;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); allocators alive; and, since the start, allocators
/// released for their age ([`retires`]).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static PEAK_ALIVE: AtomicU64 = AtomicU64::new(0);
static CREATED_TOTAL: AtomicU64 = AtomicU64::new(0);
static LIVE_CMDBUFS: AtomicU64 = AtomicU64::new(0);
static PEAK_CMDBUFS: AtomicU64 = AtomicU64::new(0);
static DROPPED_EXCESS: AtomicU64 = AtomicU64::new(0);
static IDLE_RELEASED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn alive() -> u64 {
    COUNTS[ALIVE].load(Relaxed)
}

pub(crate) fn peak() -> u64 {
    PEAK_ALIVE.load(Relaxed)
}

pub(crate) fn created_total() -> u64 {
    CREATED_TOTAL.load(Relaxed)
}

pub(crate) fn live_cmdbufs() -> u64 {
    LIVE_CMDBUFS.load(Relaxed)
}

pub(crate) fn peak_cmdbufs() -> u64 {
    PEAK_CMDBUFS.load(Relaxed)
}

pub(crate) fn dropped_excess() -> u64 {
    DROPPED_EXCESS.load(Relaxed)
}

pub(crate) fn idle_released() -> u64 {
    IDLE_RELEASED.load(Relaxed)
}

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): host lists sent that hold no work
/// by `crate::host::HostList::untouched` (no draw, dispatch, copy, clear,
/// texture state or bottom-of-pipe write; barriers on no texture and state
/// alone do not count).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// A host list with no work by that measure was sent (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn sent_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped] = [USED, RESET, LISTS, SKIPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = FREE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(Vec::len).sum::<usize>();
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists sent that hold no work (no draw, dispatch, copy, clear, texture state or bottom-of-pipe write) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them reset and free, {} released for their age since the start; host lists not sent as \
         they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        COUNTS[RETIRED].load(Relaxed),
        skipped as f64 / frames,
    );
}
