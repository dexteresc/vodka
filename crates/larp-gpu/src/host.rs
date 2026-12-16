//! The host GPU: one D3D12 device, two queues (`crate::queues`: the title's
//! graphics queue and the layer's own work on one, the title's compute
//! queues on the other), and a window to present on.
//!
//! Submissions are sent ahead and land on a thread of their own ([`late`]);
//! in the timing run every submission is waited for, so CPU and GPU never
//! overlap there.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

use crate::askwhy::{Ask, Who};
use crate::hostmem::Pool;

mod cardwait;
mod sweepfree;
pub(crate) mod sendprep;

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// The render target slots of a thread's own view heap ([`Host::rtv`]):
/// as many as a list binds at once.
const TARGET_SLOTS: u32 = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT;

/// Cached CPU descriptor slots per recording thread for RTVs and DSVs.
/// Sized well above `TARGET_SLOTS` (8) so hot frame targets stay resident and
/// an 8-MRT draw can never evict an earlier RTV from the same `OMSetRenderTargets`.
const RTV_CACHE_SLOTS: usize = 64;
const DSV_CACHE_SLOTS: usize = 32;
/// Minimum age (in calls) before a cached slot may be evicted: strictly above
/// `TARGET_SLOTS` so even a wrapped ring or mid-draw epoch invalidation cannot
/// overwrite a handle already returned for the current `OMSetRenderTargets`.
const RTV_PIN_WINDOW: u64 = 16;
const DSV_PIN_WINDOW: u64 = 4;

/// Monotonic invalidation epoch for per-thread [`TargetViews`] caches.
/// Incremented when a host texture (`HostTexture::drop`), raw target resource
/// or swap-chain back buffer (`ResizeBuffers`) is released so a
/// reused COM pointer can never match a stale cached descriptor.
static TARGET_VIEW_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[inline]
pub(crate) fn invalidate_target_views() {
    TARGET_VIEW_EPOCH.fetch_add(1, Ordering::Release);
}

type RtvKey = (usize, Option<[u32; 6]>);
type DsvKey = (usize, Option<[u32; 6]>);

/// Deterministic key for a `D3D12_RENDER_TARGET_VIEW_DESC`, reading only the
/// active union member for its `ViewDimension` (zero uninitialized padding).
fn rtv_desc_key(d: &D3D12_RENDER_TARGET_VIEW_DESC) -> Option<[u32; 6]> {
    let fmt = d.Format.0 as u32;
    let dim = d.ViewDimension.0 as u32;
    // SAFETY: reading only the union field matching `d.ViewDimension`.
    unsafe {
        Some(match d.ViewDimension {
            D3D12_RTV_DIMENSION_BUFFER => {
                let b = d.Anonymous.Buffer;
                [fmt, dim, b.FirstElement as u32, (b.FirstElement >> 32) as u32, b.NumElements, 0]
            }
            D3D12_RTV_DIMENSION_TEXTURE1D => [fmt, dim, d.Anonymous.Texture1D.MipSlice, 0, 0, 0],
            D3D12_RTV_DIMENSION_TEXTURE1DARRAY => {
                let t = d.Anonymous.Texture1DArray;
                [fmt, dim, t.MipSlice, t.FirstArraySlice, t.ArraySize, 0]
            }
            D3D12_RTV_DIMENSION_TEXTURE2D => {
                let t = d.Anonymous.Texture2D;
                [fmt, dim, t.MipSlice, t.PlaneSlice, 0, 0]
            }
            D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
                let t = d.Anonymous.Texture2DArray;
                [fmt, dim, t.MipSlice, t.FirstArraySlice, t.ArraySize, t.PlaneSlice]
            }
            D3D12_RTV_DIMENSION_TEXTURE2DMS => [fmt, dim, 0, 0, 0, 0],
            D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => {
                let t = d.Anonymous.Texture2DMSArray;
                [fmt, dim, t.FirstArraySlice, t.ArraySize, 0, 0]
            }
            D3D12_RTV_DIMENSION_TEXTURE3D => {
                let t = d.Anonymous.Texture3D;
                [fmt, dim, t.MipSlice, t.FirstWSlice, t.WSize, 0]
            }
            _ => return None,
        })
    }
}

/// Deterministic key for a `D3D12_DEPTH_STENCIL_VIEW_DESC`, reading only the
/// active union member for its `ViewDimension`.
fn dsv_desc_key(d: &D3D12_DEPTH_STENCIL_VIEW_DESC) -> Option<[u32; 6]> {
    let fmt = d.Format.0 as u32;
    let dim = d.ViewDimension.0 as u32;
    let flags = d.Flags.0 as u32;
    // SAFETY: reading only the union field matching `d.ViewDimension`.
    unsafe {
        Some(match d.ViewDimension {
            D3D12_DSV_DIMENSION_TEXTURE1D => [fmt, dim, flags, d.Anonymous.Texture1D.MipSlice, 0, 0],
            D3D12_DSV_DIMENSION_TEXTURE1DARRAY => {
                let t = d.Anonymous.Texture1DArray;
                [fmt, dim, flags, t.MipSlice, t.FirstArraySlice, t.ArraySize]
            }
            D3D12_DSV_DIMENSION_TEXTURE2D => [fmt, dim, flags, d.Anonymous.Texture2D.MipSlice, 0, 0],
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                let t = d.Anonymous.Texture2DArray;
                [fmt, dim, flags, t.MipSlice, t.FirstArraySlice, t.ArraySize]
            }
            D3D12_DSV_DIMENSION_TEXTURE2DMS => [fmt, dim, flags, 0, 0, 0],
            D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                let t = d.Anonymous.Texture2DMSArray;
                [fmt, dim, flags, t.FirstArraySlice, t.ArraySize, 0]
            }
            _ => return None,
        })
    }
}

/// Fixed-capacity CLOCK-pinned descriptor-slot cache.
///
/// Stores only plain-data keys (never `ID3D12Resource` COM references, so zero
/// VRAM retention). `next` and `last_used` are preserved across `clear()` so a
/// concurrent epoch invalidation mid-draw can never overwrite a slot already
/// returned to the caller for the same `OMSetRenderTargets` call.
struct ViewSlotCache<K: Copy + Eq + std::hash::Hash, const N: usize, const PIN: u64> {
    map: FastMap<K, usize>,
    keys: [Option<K>; N],
    last_used: [u64; N],
    next: usize,
    tick: u64,
}

impl<K: Copy + Eq + std::hash::Hash, const N: usize, const PIN: u64> ViewSlotCache<K, N, PIN> {
    fn new() -> Self {
        Self {
            map: FastMap::default(),
            keys: [None; N],
            last_used: [0; N],
            next: 0,
            tick: PIN,
        }
    }

    /// Invalidates all cached key mappings without resetting `next` or `last_used`
    /// so handles returned within the last `PIN` calls remain untouched.
    fn clear(&mut self) {
        self.map.clear();
        self.keys.fill(None);
    }

    /// Returns `(slot, hit)`. On miss (`hit == false`), reserves a slot not used
    /// within the last `PIN` calls and binds `key` to it for the caller to fill.
    fn lookup_or_alloc(&mut self, key: K) -> (usize, bool) {
        self.tick = self.tick.wrapping_add(1);
        if let Some(&slot) = self.map.get(&key) {
            self.last_used[slot] = self.tick;
            return (slot, true);
        }
        let mut slot = self.next;
        for _ in 0..N {
            if self.tick.wrapping_sub(self.last_used[slot]) >= PIN {
                break;
            }
            slot = (slot + 1) % N;
        }
        if let Some(old) = self.keys[slot].replace(key) {
            self.map.remove(&old);
        }
        self.map.insert(key, slot);
        self.last_used[slot] = self.tick;
        self.next = (slot + 1) % N;
        (slot, false)
    }
}

/// A thread's own host target view heaps ([`Host::rtv`], [`Host::dsv`]):
/// cached CPU-only RTV/DSV descriptor heaps (plus uncached fallback scratch
/// slots at the end of each heap for unknown view dimensions), with heap start
/// handles queried once at thread initialization. The heaps are released when
/// the thread ends; the host device, static, outlives them.
struct TargetViews {
    _rtvs: ID3D12DescriptorHeap,
    _dsvs: ID3D12DescriptorHeap,
    rtv_start: usize,
    dsv_start: usize,
    epoch: u64,
    rtv_cache: ViewSlotCache<RtvKey, RTV_CACHE_SLOTS, RTV_PIN_WINDOW>,
    dsv_cache: ViewSlotCache<DsvKey, DSV_CACHE_SLOTS, DSV_PIN_WINDOW>,
}

thread_local! {
    static TARGET_VIEWS: std::cell::RefCell<Option<TargetViews>> = const { std::cell::RefCell::new(None) };
}

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    /// The host queues, by `crate::queues::GRAPHICS` and `COMPUTE`.
    queues: [ID3D12CommandQueue; 2],
    /// Each queue's fence, signalled behind what goes to it.
    fences: [ID3D12Fence; 2],
    /// The last value signalled on each queue's fence, behind the
    /// submission lock.
    submitted: Mutex<[u64; 2]>,
    /// The same values once their signals are on the queues, for threads
    /// that do not hold the submission lock (the relay's fetch).
    signalled: [std::sync::atomic::AtomicU64; 2],
    /// Per queue, the value of the other queue's fence it was told to wait
    /// for last ([`Host::order`]); held while a wait is put on a queue, so
    /// that what any thread sends after it is behind it.
    waited: Mutex<[u64; 2]>,
    /// Per host queue, the other queue's fence value the title's waits put
    /// its work behind, the highest so far ([`Host::title_ordered`]).
    ordered: [std::sync::atomic::AtomicU64; 2],
    /// A send of the layer's went to the graphics queue in the submission
    /// being prepared ([`Host::graphics_send`], [`Host::sends_signal`]).
    sends_made: std::sync::atomic::AtomicBool,
    /// The graphics queue's fence value signalled behind the layer's last
    /// sends ([`Host::sends_signal`]).
    sends_at: std::sync::atomic::AtomicU64,
    /// The copy queue: copies from upload memory into buffers in the
    /// card's memory, run beside the host queues ([`Host::copy_send`]); its
    /// fence, signalled behind each send.
    copy_queue: ID3D12CommandQueue,
    copy_fence: ID3D12Fence,
    /// The last value signalled on `copy_fence` (sent under the submission
    /// lock).
    copy_sent: std::sync::atomic::AtomicU64,
    /// Per host queue, the value of `copy_fence` it was told to wait for
    /// last, or found reached ([`Host::behind_copies`]).
    copy_waited: Mutex<[u64; 2]>,
    /// Signalled on the graphics queue behind changes to the tile mappings
    /// of the pieces' buffers ([`Host::geometry_tiles_sent`]): the last
    /// value signalled, and the value the copy queue was told to wait for
    /// last ([`Host::copies_behind_tiles`]). Both under the submission lock.
    tiles_fence: ID3D12Fence,
    tiles_sent: std::sync::atomic::AtomicU64,
    tiles_waited: std::sync::atomic::AtomicU64,
    /// Waited on under the submission lock, for `fences[GRAPHICS]`.
    event: HANDLE,
    /// The sizes of render target and depth-stencil descriptors, for the slots
    /// of the threads' own view heaps ([`TargetViews`]).
    rtv_size: u32,
    dsv_size: u32,
    /// With `LARP_D3D12_DEBUG` set: the debug layer's messages.
    messages: Option<ID3D12InfoQueue>,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// Use the unoptimized tiled-shadow shader on affected Blackwell drivers.
    shadow_od: bool,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<Vec<(u64, Retired)>> = Mutex::new(Vec::new());
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Host submissions started so far, and the number up to which they have
/// finished: what is noted at the first is read by no list the card may
/// still run once the second has reached it.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// A list of ours sent ahead of a submission, open, and the lease of the
/// allocator it records from (`crate::allocators`).
type Small = (crate::allocators::Lease, ID3D12GraphicsCommandList);

/// The graphics queue's lists of the layer's sends ([`Host::small_list`]:
/// readback objects' bytes up to their copies, [`Host::small_send`]; the
/// texture events' uploads; title lists' waits
/// recorded anew), each with the submission it went in, the lease of the
/// allocator it was recorded from and the copies it names, held until that
/// submission has finished ([`FINISHED`]); then the lease goes back and the
/// list is used again.
type SmallList = (
    u64,
    Option<crate::allocators::Lease>,
    ID3D12GraphicsCommandList,
    Vec<std::sync::Arc<crate::shadow::Shadow>>,
);
static SMALL_LISTS: Mutex<Vec<SmallList>> = Mutex::new(Vec::new());
static SMALL_COMPUTE_LISTS: Mutex<Vec<SmallList>> = Mutex::new(Vec::new());

/// The copy queue's lists ([`Host::copy_send`]), each with the submission
/// it went ahead of and the lease of the allocator it was recorded from:
/// given back, and the list used again, once that submission has finished
/// ([`FINISHED`]), which its queue ran behind the list's copies.
type CopyList = (u64, Option<crate::allocators::Lease>, ID3D12GraphicsCommandList);
static COPY_LISTS: Mutex<Vec<CopyList>> = Mutex::new(Vec::new());

/// Keeps `small`, closed and sent ahead of submission `number`, with the
/// copies it names ([`SMALL_LISTS`]).
fn keep_small(number: u64, small: Small, held: Vec<std::sync::Arc<crate::shadow::Shadow>>) {
    keep_small_for(false, number, small, held);
}

fn keep_small_for(
    compute: bool,
    number: u64,
    (lease, list): Small,
    held: Vec<std::sync::Arc<crate::shadow::Shadow>>,
) {
    lease.closed();
    let pool = if compute { &SMALL_COMPUTE_LISTS } else { &SMALL_LISTS };
    pool.lock().unwrap_or_else(|e| e.into_inner()).push((number, Some(lease), list, held));
}

/// Keeps `copy`, closed and sent ahead of submission `number` on the copy
/// queue ([`COPY_LISTS`]).
fn keep_copy(number: u64, (lease, list): Small) {
    lease.closed();
    COPY_LISTS.lock().unwrap_or_else(|e| e.into_inner()).push((number, Some(lease), list));
}

/// Copy-queue work still needs a fence signal ([`Host::signal_copies`]).
static COPIES_UNSIGNALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Adapted from VGLALALA/vodka-rdna b6572d08, via iceboerg00/larp-amd
// be97eb5 (GPL-3.0). Keep the extra ordering opt-in on other adapters.
fn new_tiles_after_copies(amd: bool, setting: Option<&str>) -> bool {
    match setting.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => amd,
    }
}

#[cfg(test)]
mod tile_copy_tests {
    use super::new_tiles_after_copies;

    #[test]
    fn new_mappings_default_to_copy_ordering_only_on_amd() {
        for setting in [None, Some(""), Some("unknown")] {
            assert!(new_tiles_after_copies(true, setting));
            assert!(!new_tiles_after_copies(false, setting));
        }
    }

    #[test]
    fn new_mappings_allow_explicit_copy_ordering_overrides() {
        for amd in [false, true] {
            assert!(!new_tiles_after_copies(amd, Some(" 0 ")));
            assert!(new_tiles_after_copies(amd, Some(" 1 ")));
        }
    }
}

/// Since the last frame line: host submissions whose queue was to go behind
/// copies of the copy queue it was not behind yet ([`Host::behind_copies`]),
/// and of them those for which the copy queue had not reached them (a wait
/// was put on the queue).
static COPY_WAITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame line: per [`CopyClass`], the copies the copy queue
/// was sent and their bytes; then its lists (each an `ExecuteCommandLists`
/// call of its own) and its fence signals.
static COPY_COUNTS: [std::sync::atomic::AtomicU64; 2 * COPY_CLASSES + 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2 * COPY_CLASSES + 2];
const COPY_LIST_COUNT: usize = 2 * COPY_CLASSES;
const COPY_SIGNAL_COUNT: usize = 2 * COPY_CLASSES + 1;

/// What a copy on the copy queue carries (for the counts only).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum CopyClass {
    /// The fed graphics heap (`crate::heapfeed`).
    Heap = 0,
    /// A buffer object's bytes (`crate::bufobj`, `crate::shadow::owned_sends`).
    Object = 1,
    /// A taken buffer's bytes (`crate::wcheap`, `crate::shadow::owned_sends`).
    Taken = 2,
    /// Pieces' bytes (`crate::pieces`, [`Host::pieces_send`]).
    Pieces = 3,
}

/// How many [`CopyClass`]es there are.
const COPY_CLASSES: usize = 4;

/// A copy the copy queue makes ([`Host::copy_send`]): `len` bytes from
/// `offset` of upload buffer `from` to offset `at` of buffer `to` in the
/// card's memory.
pub(crate) struct CopyUp<R = ID3D12Resource> {
    pub(crate) class: CopyClass,
    pub(crate) to: R,
    pub(crate) from: R,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

impl<R: std::borrow::Borrow<ID3D12Resource>> CopyUp<R> {
    fn upload(&self) -> copy_stream::Upload {
        copy_stream::Upload {
            to: self.to.borrow().as_raw() as usize,
            from: self.from.borrow().as_raw() as usize,
            at: self.at,
            offset: self.offset,
            len: self.len,
            class: self.class as usize,
        }
    }
}

mod copy_stream;

/// One copy-list recording per preparation phase. Each drain resolves its
/// own overlaps. Heap, pieces and owned buffers have disjoint destinations,
/// so no decay boundary is needed between those drains in the same phase.
struct CopyBatch<L = Small> {
    open: Option<L>,
    counts: [u64; 2 * COPY_CLASSES],
    needs_tiles_wait: bool,
}

impl<L> CopyBatch<L> {
    fn new() -> Self {
        Self { open: None, counts: [0; 2 * COPY_CLASSES], needs_tiles_wait: false }
    }

    fn record_with(
        &mut self,
        n: usize,
        upload: impl Fn(usize) -> copy_stream::Upload,
        behind_tiles: bool,
        open: impl FnOnce() -> L,
        mut emit: impl FnMut(&mut L, usize, u64, u64, u64) -> CopyClass,
    ) {
        let plan = copy_stream::prepare(n, &upload);
        if plan.is_empty() {
            return;
        }
        let list = self.open.get_or_insert_with(open);
        self.needs_tiles_wait |= behind_tiles;
        crate::submitzones::host(|| {
            plan.emit(upload, |index, at, offset, len| {
                let class = emit(list, index, at, offset, len);
                self.counts[2 * class as usize] += 1;
                self.counts[2 * class as usize + 1] += len;
            });
        });
    }

    fn flush_with(&mut self, send: impl FnOnce(L, bool, [u64; 2 * COPY_CLASSES])) {
        if let Some(list) = self.open.take() {
            send(list, std::mem::take(&mut self.needs_tiles_wait), std::mem::take(&mut self.counts));
        }
    }
}

impl CopyBatch {
    fn record<R: std::borrow::Borrow<ID3D12Resource>>(&mut self, host: &Host, copies: &[CopyUp<R>], behind_tiles: bool) {
        let _zone = larp_tracy::zone!("copy_send");
        self.record_with(
            copies.len(),
            |i| copies[i].upload(),
            behind_tiles,
            || host.copy_list().unwrap_or_else(|| fail(format_args!("no list for the copy queue"))),
            |(_, list), i, at, offset, len| {
                let copy = &copies[i];
                // SAFETY: the caller keeps both buffers until this submission
                // finishes. The list stays open until the phase is flushed.
                unsafe { list.CopyBufferRegion(copy.to.borrow(), at, copy.from.borrow(), offset, len) };
                copy.class
            },
        );
    }

    fn flush(&mut self, host: &Host, number: u64) {
        self.flush_with(|(lease, list), behind_tiles, counts| {
            // Include mappings made by both sparse and poolheap in one wait.
            if behind_tiles {
                host.copies_behind_tiles();
            }
            // SAFETY: one open copy list on its own lease, retained below.
            let sent = unsafe {
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    list.Close()?;
                    crate::residency::execute(&host.copy_queue, &[Some((*list).clone())]);
                    Ok(())
                })
            };
            if let Err(e) = sent {
                fail(format_args!("copies could not be sent on the copy queue ({e})"));
            }
            keep_copy(number, (lease, list));
            for (counter, count) in COPY_COUNTS.iter().zip(counts) {
                if count != 0 {
                    counter.fetch_add(count, Ordering::Relaxed);
                }
            }
            COPY_COUNTS[COPY_LIST_COUNT].fetch_add(1, Ordering::Relaxed);
            COPIES_UNSIGNALLED.store(true, Ordering::Relaxed);
        });
    }
}

/// One upload's surviving destination bytes, `[from, to)`.
#[derive(Clone, Copy)]
struct CopySpan {
    copy: usize,
    from: u64,
    to: u64,
}

/// Find the last upload to each destination byte. The input gives the
/// destination buffer, offset and length in upload order. Sources are
/// immutable staging memory and destinations are separate, non-aliasing
/// buffers. The resulting copies write disjoint ranges in destination order.
fn copy_spans(places: impl ExactSizeIterator<Item = (usize, u64, u64)>) -> Vec<CopySpan> {
    let mut starts = Vec::with_capacity(places.len());
    starts.extend(places.enumerate().filter_map(|(index, (buffer, at, len))| {
        (len != 0).then_some((buffer, at, index, at + len))
    }));
    starts.sort_unstable();
    let mut spans: Vec<CopySpan> = Vec::with_capacity(starts.len());
    let mut active = std::collections::BinaryHeap::new();
    for buffer in starts.chunk_by(|a, b| a.0 == b.0) {
        let mut next = buffer.iter().peekable();
        let mut at = buffer[0].1;
        loop {
            while let Some(&&(_, from, index, end)) = next.peek() {
                if from > at {
                    break;
                }
                active.push((index, end));
                next.next();
            }
            while active.peek().is_some_and(|&(_, end)| end <= at) {
                active.pop();
            }
            let chosen = active.peek().copied();
            let boundary = next.peek().map(|s| s.1);
            let Some((copy, end)) = chosen else {
                let Some(from) = boundary else { break };
                at = from;
                continue;
            };
            let to = boundary.map_or(end, |from| from.min(end));
            if let Some(last) = spans.last_mut()
                && last.copy == copy && last.to == at
            {
                last.to = to;
            } else {
                spans.push(CopySpan { copy, from: at, to });
            }
            at = to;
        }
    }
    spans
}

#[cfg(test)]
mod copy_span_tests {
    use super::{CopyBatch, CopyClass, copy_spans, copy_stream};

    #[test]
    fn copy_batch_opens_once_per_nonempty_phase_and_unions_tile_waits() {
        let mut batch = CopyBatch::new();
        let opens = std::cell::Cell::new(0);
        let record = |batch: &mut CopyBatch<Vec<(usize, u64, u64, u64)>>, class: CopyClass, tiled, spans: &[(u64, u64)]| {
            batch.record_with(
                spans.len(),
                |i| copy_stream::Upload {
                    to: class as usize,
                    from: i + 10,
                    at: spans[i].0,
                    offset: 0,
                    len: spans[i].1,
                    class: class as usize,
                },
                tiled,
                || {
                    opens.set(opens.get() + 1);
                    Vec::new()
                },
                |list, i, at, offset, len| {
                    list.push((i, at, offset, len));
                    class
                },
            );
        };
        record(&mut batch, CopyClass::Pieces, true, &[]);
        record(&mut batch, CopyClass::Taken, true, &[(0, 0)]);
        batch.flush_with(|_, _, _| panic!("empty batch"));
        assert_eq!(opens.get(), 0);
        record(&mut batch, CopyClass::Heap, false, &[(0, 12), (4, 4)]);
        assert!(!batch.needs_tiles_wait);
        record(&mut batch, CopyClass::Pieces, true, &[(0, 6)]);
        record(&mut batch, CopyClass::Object, true, &[(0, 5)]);
        record(&mut batch, CopyClass::Taken, false, &[(0, 7)]);
        assert_eq!(opens.get(), 1);
        let mut sends = 0;
        batch.flush_with(|list, wait, counts| {
            assert!(wait);
            assert_eq!(list.len(), 6);
            assert_eq!(&list[..3], &[(0, 0, 0, 4), (1, 4, 0, 4), (0, 8, 8, 4)]);
            assert_eq!(counts, [3, 12, 1, 5, 1, 7, 1, 6]);
            sends += 1;
        });
        batch.flush_with(|_, _, _| panic!("phase already flushed"));
        record(&mut batch, CopyClass::Heap, false, &[(2, 9)]);
        batch.flush_with(|list, wait, counts| {
            assert!(!wait);
            assert_eq!(list, [(0, 2, 0, 9)]);
            assert_eq!(counts, [1, 9, 0, 0, 0, 0, 0, 0]);
            sends += 1;
        });
        assert_eq!((opens.get(), sends), (2, 2));
    }

    #[test]
    fn batches_match_uploads_applied_in_order() {
        // Nested overwrites, a covered upload, a partial overwrite, an
        // adjacent range, a gap and an independent destination.
        let uploads = [(0, 0, 12), (0, 3, 2), (1, 3, 2), (0, 2, 5), (0, 9, 6), (0, 15, 1), (0, 18, 2), (1, 5, 0)];
        let mut expected = [[None; 24]; 2];
        for (index, &(buffer, at, len)) in uploads.iter().enumerate() {
            for offset in 0..len {
                expected[buffer][(at + offset) as usize] = Some((index, offset));
            }
        }
        let mut actual = [[None; 24]; 2];
        for span in copy_spans(uploads.into_iter()) {
            let (buffer, at, len) = uploads[span.copy];
            assert!(at <= span.from && span.from < span.to && span.to <= at + len);
            for pos in span.from..span.to {
                assert!(actual[buffer][pos as usize].replace((span.copy, pos - at)).is_none());
            }
        }
        assert_eq!(actual, expected);
        assert!(copy_spans([(0, 0, 0)].into_iter()).is_empty());
    }
}

/// The report's line of the copy queue, per frame: copies and
/// megabytes by [`CopyClass`], lists and fence signals, and the host
/// submissions put behind it ([`Host::behind_copies`]) with those it had
/// not reached. Said only when there is something to say.
pub(crate) fn copy_line(frames: f64) {
    let c: [u64; 2 * COPY_CLASSES + 2] = std::array::from_fn(|i| COPY_COUNTS[i].swap(0, Ordering::Relaxed));
    let waits = COPY_WAITS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if c.iter().all(|&v| v == 0) && waits == [0, 0] {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let class = |k: CopyClass| (n(c[2 * k as usize]), mb(c[2 * k as usize + 1]));
    let [h, o, t, w] = [CopyClass::Heap, CopyClass::Object, CopyClass::Taken, CopyClass::Pieces].map(class);
    tracing::debug!(
        "the copy queue per frame: copies sent (MB) of the fed graphics heap {:.1} ({:.2}), of buffer objects {:.1} \
         ({:.2}), of taken buffers {:.1} ({:.2}), of pieces {:.1} ({:.2}); {:.1} lists, {:.1} fence \
         signals; host submissions put behind it {:.1}, of them {:.1} it had not reached",
        h.0,
        h.1,
        o.0,
        o.1,
        t.0,
        t.1,
        w.0,
        w.1,
        n(c[COPY_LIST_COUNT]),
        n(c[COPY_SIGNAL_COUNT]),
        n(waits[0]),
        n(waits[1]),
    );
}

/// A retired object, dropped on whatever thread finishes the submission.
struct Retired(#[allow(dead_code)] Box<dyn std::any::Any>);
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] as it was last moved ([`tick`]): at every submission, at
/// every frame begun and every 100 ms by the thread that watches for stalls
/// (`crate::stall`). 0: not moved yet. A host object is noted as used at
/// every bind that names it (a run's profile: the clock was 4% of the
/// recording threads' samples), for an idle time of seconds.
static COARSE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Moves [`COARSE_MS`] to the clock (never back, whichever thread moves it
/// last).
pub(crate) fn tick() {
    COARSE_MS.fetch_max(now_ms(), Ordering::Relaxed);
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start, by [`COARSE_MS`] (the clock itself until that is
/// first moved). Host copies of title memory and host textures note when
/// they were last used with it.
pub(crate) fn moment() -> u64 {
    let ms = match COARSE_MS.load(Ordering::Relaxed) {
        0 => now_ms(),
        ms => ms,
    };
    (crate::frame::current() << 32) | ((ms / 100) & 0xffff_ffff)
}

/// A number no earlier call gave, never 0: what a container of the bind
/// path's takes each time it is emptied (a host list's [`HostList::id`] at
/// its reset), so that a note of the number says "this container, with
/// nothing emptied since", whichever list or state is pooled and used again.
pub(crate) fn fresh_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Notes in `used` that it was used at this [`moment`]: stored only where
/// that changes, so that threads binding the same object within a tenth of
/// a second read its line and leave it shared.
pub(crate) fn note_used(used: &std::sync::atomic::AtomicU64) {
    let now = moment();
    if used.load(Ordering::Relaxed) != now {
        used.store(now, Ordering::Relaxed);
    }
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// The commit headroom on the host in bytes: the memory the system could
/// still hand out before the commit limit (RAM plus the pagefile) is
/// reached (`GlobalMemoryStatusEx`'s `ullAvailPageFile`). The other half
/// of [`available_physical_ram`] for a caller that must not push a host
/// into the pagefile: free physical RAM alone says nothing about the
/// commit charge already standing against it.
pub(crate) fn available_commit_headroom() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPageFile)
}

/// Optional card mirrors only. Adapted from dazacode's VODKA #919
/// (LarpCity #1162, Kelvaroq 0091/0099). Opt in with a positive MiB
/// count. A system-only mirror can itself need a CPU snapshot on writes.
fn host_ram_floor_mb(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(1 << 26)
}

static SHADOW_RAM_LOW: AtomicBool = AtomicBool::new(false);

/// Seed once at device creation, then share the idle sweep's sample
/// (normally once a second). Keep sampling even without loose windows
/// so the gate can reopen. A failed query leaves placement unrestricted.
pub(crate) fn sample_shadow_ram(have_windows: bool) -> Option<u64> {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    let floor = *FLOOR.get_or_init(|| host_ram_floor_mb(std::env::var("LARP_HOST_RAM_FLOOR_MB").ok().as_deref()));
    update_shadow_ram(&SHADOW_RAM_LOW, floor, have_windows, available_physical_ram)
}

fn update_shadow_ram(
    low: &AtomicBool,
    floor_mb: u64,
    have_windows: bool,
    sample: impl FnOnce() -> Option<u64>,
) -> Option<u64> {
    if floor_mb == 0 && !have_windows {
        return None;
    }
    let available = sample();
    if floor_mb != 0 {
        let below = available.is_some_and(|bytes| (bytes >> 20) < floor_mb);
        if low.swap(below, Ordering::Relaxed) != below {
            tracing::debug!(floor_mb, available_mb = ?available.map(|n| n >> 20), below, "shadow card copies: RAM floor crossed");
        }
    }
    available
}

pub(crate) fn shadow_ram_ok() -> bool {
    !SHADOW_RAM_LOW.load(Ordering::Relaxed)
}

#[cfg(test)]
mod host_ram_tests {
    use super::*;

    #[test]
    fn floor_is_opt_in_and_bounded() {
        for value in [None, Some(""), Some("bad"), Some("-1"), Some(" 0 ")] {
            assert_eq!(host_ram_floor_mb(value), 0);
        }
        assert_eq!(host_ram_floor_mb(Some(" 768 ")), 768);
        assert_eq!(host_ram_floor_mb(Some("999999999")), 1 << 26);
    }

    #[test]
    fn disabled_adds_no_query_and_preserves_idle_sampling() {
        let low = AtomicBool::new(false);
        assert_eq!(update_shadow_ram(&low, 0, false, || panic!("unexpected RAM query")), None);
        assert_eq!(update_shadow_ram(&low, 0, true, || Some(0)), Some(0));
        assert!(!low.load(Ordering::Relaxed));
    }

    #[test]
    fn sweep_reuses_one_sample_and_recovers_even_without_windows() {
        let low = AtomicBool::new(false);
        let floor = 768 << 20;
        let available = update_shadow_ram(&low, 768, true, || Some(floor - 1));
        assert_eq!(available, Some(floor - 1));
        assert!(low.load(Ordering::Relaxed));
        update_shadow_ram(&low, 768, false, || Some(floor));
        assert!(!low.load(Ordering::Relaxed));
        update_shadow_ram(&low, 768, false, || Some(0));
        assert!(low.load(Ordering::Relaxed));
        update_shadow_ram(&low, 768, false, || None);
        assert!(!low.load(Ordering::Relaxed));
    }
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (loose
/// shadows), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Releases allocator leases and held shadow references on finished small and
/// copy lists outside the list mutexes so idle allocators and windows can be
/// reclaimed promptly.
fn sweep_finished_lists(finished: u64) {
    let mut dropped_leases = Vec::new();
    let mut dropped_shadows = Vec::new();
    for pool_lock in [&SMALL_LISTS, &SMALL_COMPUTE_LISTS] {
        if let Ok(mut pool) = pool_lock.try_lock() {
            for (n, lease, _, held) in pool.iter_mut() {
                if *n <= finished {
                    if let Some(l) = lease.take() {
                        dropped_leases.push(l);
                    }
                    if !held.is_empty() {
                        dropped_shadows.append(held);
                    }
                }
            }
        }
    }
    if let Ok(mut pool) = COPY_LISTS.try_lock() {
        for (n, lease, _) in pool.iter_mut() {
            if *n <= finished
                && let Some(l) = lease.take()
            {
                dropped_leases.push(l);
            }
        }
    }
    drop(dropped_shadows);
    drop(dropped_leases);
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory).
fn sweep() {
    tick();
    // Staged views, every few frames (`crate::descriptor::stage`).
    crate::descriptor::stage::sweep();
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    crate::pipeline::save_lists_soon();
    crate::drivercache::start();
    let finished = finished();
    sweep_finished_lists(finished);
    crate::allocators::trim_idle();
    crate::shadow::let_go_idle();
    crate::heaps::trim_idle_card_spare();
    crate::shadow::trim_uploads(finished, now);
    crate::heapfeed::trim_uploads(finished, now);
}

/// Detach completed leases while the pool is locked. The native allocator
/// reset and free-list insertion happen only after the lock is released.
fn completed_leases<'a, L: 'a>(
    entries: impl Iterator<Item = (u64, &'a mut Option<L>)>,
    finished: u64,
) -> Vec<L> {
    entries.filter_map(|(n, lease)| if n <= finished { lease.take() } else { None }).collect()
}

/// The number of the last submission finished (waited for, or landed).
pub(crate) fn finished() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

/// The number of the last submission started.
pub(crate) fn started() -> u64 {
    STARTED.load(Ordering::Acquire)
}

/// `LARP_NOTE_BUFFERS=1`: whether host objects of 1 MiB or more are
/// logged as they are made and as they go ([`note_buffer`], [`note_texture`]).
fn notes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_NOTE_BUFFERS").is_some_and(|v| v == "1"))
}

/// `LARP_NOTE_BUFFERS=1`: a log line for each host buffer of 1 MiB or
/// more as it is made (what it is for, its size, its address on the card),
/// and one as the host destroys it ([`Gone`]), to name the objects whose
/// memory a fault report's address lay in: the report lists every range
/// that ever held the address, with the times it was bound and unbound.
pub(crate) fn note_buffer(what: &'static str, buffer: &ID3D12Resource, size: u64) {
    if size < (1 << 20) || !notes_on() {
        return;
    }
    // SAFETY: a plain query of a buffer.
    let at = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(what, size, at = format_args!("{at:#x}"), "noted host objects: a buffer made");
    Gone::attach(buffer, what, format!("size={size} at={at:#x}"));
}

/// `LARP_NOTE_BUFFERS=1`: as [`note_buffer`], for a host texture of 1 MiB
/// or more (by the host's allocation size). D3D12 gives a texture no address
/// on the card: the fault report names its range by the image's size, levels
/// and format, so its line gives those.
pub(crate) fn note_texture(what: &'static str, texture: &ID3D12Resource) {
    if !notes_on() {
        return;
    }
    let Some(host) = host() else { return };
    // SAFETY: plain queries of a live texture and the device.
    let (desc, size) = unsafe {
        let desc = texture.GetDesc();
        (desc, host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes)
    };
    if size < (1 << 20) {
        return;
    }
    let shape = format!(
        "size={size} {}x{}x{} levels={} format={} flags={:#x}",
        desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels, desc.Format.0, desc.Flags.0
    );
    tracing::debug!(what, "noted host objects: a texture made, {shape}");
    Gone::attach(texture, what, shape);
}

/// What a noted host object was, logged when the host destroys the object:
/// kept as private data of the object, which the host releases when it
/// destroys it, after it gave back the object's memory (vkd3d-proton
/// `d3d12_resource_destroy`, as D3D12 does). A minimal COM object: its first
/// field is the table of `IUnknown`'s three methods.
#[repr(C)]
struct Gone {
    methods: &'static GoneMethods,
    refs: AtomicU32,
    what: &'static str,
    shape: String,
    /// The object, as [`LET_GO`] has it.
    #[cfg(feature = "diagnostics")]
    object: usize,
}

#[repr(C)]
struct GoneMethods {
    query: unsafe extern "system" fn(*mut std::ffi::c_void, *const windows::core::GUID, *mut *mut std::ffi::c_void) -> windows::core::HRESULT,
    add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
}

/// The key of [`Gone`] in an object's private data.
const GONE_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f14);

static GONE_METHODS: GoneMethods = GoneMethods { query: Gone::query, add_ref: Gone::add_ref, release: Gone::release };

impl Gone {
    /// Gives `object` a [`Gone`] that logs `what` and `shape` when the host
    /// destroys it.
    fn attach(object: &ID3D12Resource, what: &'static str, shape: String) {
        Gone::attach_as(object, &GONE_KEY, what, shape);
    }

    /// [`Gone::attach`] under `key`: an object has one `Gone` for each key.
    fn attach_as(object: &ID3D12Resource, key: &windows::core::GUID, what: &'static str, shape: String) {
        let gone = Box::into_raw(Box::new(Gone {
            methods: &GONE_METHODS,
            refs: AtomicU32::new(1),
            what,
            shape,
            #[cfg(feature = "diagnostics")]
            object: object.as_raw() as usize,
        }));
        // SAFETY: a COM object of ours, its first field its method table;
        // the `IUnknown` made here owns the reference it was made with.
        let unknown = unsafe { windows::core::IUnknown::from_raw(gone.cast()) };
        // SAFETY: a plain call on a live object; the host takes a reference
        // of its own.
        if let Err(e) = unsafe { object.SetPrivateDataInterface(key, &unknown) } {
            tracing::warn!(error = %e, what, "noted host objects: one takes no private data; its end is not said");
        }
    }

    unsafe extern "system" fn query(
        this: *mut std::ffi::c_void,
        iid: *const windows::core::GUID,
        out: *mut *mut std::ffi::c_void,
    ) -> windows::core::HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller passes an interface id and a place for the answer.
        unsafe {
            if !iid.is_null() && *iid == windows::core::IUnknown::IID {
                Gone::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        unsafe { &*this.cast::<Gone>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        let left = unsafe { &*this.cast::<Gone>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `attach`.
            let gone = unsafe { Box::from_raw(this.cast::<Gone>()) };
            #[cfg(feature = "diagnostics")]
            if gone.what == crate::shows::WHAT {
                crate::shows::gone(gone.object, &gone.shape);
                return left;
            }
            tracing::debug!(what = gone.what, "noted host objects: one gone, {}", gone.shape);
            #[cfg(feature = "diagnostics")]
            if gone.what == LET_GO_WHAT {
                let mut let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(map) = let_go.as_mut() {
                    map.remove(&gone.object);
                    LET_GO_N.store(map.len(), Ordering::Relaxed);
                }
            }
        }
        left
    }
}

/// The key of `crate::shows`'s [`Gone`] in an object's private data.
#[cfg(feature = "diagnostics")]
const SHOWN_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f16);

/// Diagnostics (`crate::shows`): `object`, written into a descriptor for
/// the first time, tells that record its end, with `shape`.
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_shown(object: &ID3D12Resource, shape: String) {
    Gone::attach_as(object, &SHOWN_KEY, crate::shows::WHAT, shape);
}

/// Diagnostics: the host textures a freed slot's host slot showed when it
/// was made null with the slot still held back from the title's pool
/// (`crate::descriptor::host`, `HostHeap::make_from`; `crate::slotfree`),
/// by the object's address with what was said of it, from that null until
/// the host destroys the texture ([`Gone`] under [`LET_GO_KEY`]). A card
/// fault's dump has named destroyed textures of the sizes such nulls let
/// go, read by a program half a minute after: the lines say whether the
/// null is what ends the texture (who else holds it then), when the host
/// destroys it, and whether a slot is made of it again in between
/// ([`shown_after_let_go`]); named objects carry the null in their name,
/// so a dump says whether its texture is one of these.
#[cfg(feature = "diagnostics")]
static LET_GO: Mutex<Option<FastMap<usize, String>>> = Mutex::new(None);
#[cfg(feature = "diagnostics")]
static LET_GO_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
const LET_GO_WHAT: &str = "a texture let go at a held slot's null";
/// The key of [`LET_GO`]'s [`Gone`] in a texture's private data.
#[cfg(feature = "diagnostics")]
const LET_GO_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f15);

/// Diagnostics ([`LET_GO`]): the host slot `slot` of the title slot at
/// `handle` is made null while the title's pool has not the slot back, and
/// lets go of `texture`, which it showed (the caller holds `texture` by a
/// reference of its own beside the slot's). `others`: the other slots of
/// the heap that keep the texture, how many and the first of them; asked
/// only when something beside the slot holds it, and at most
/// [`LET_GO_LOOKS`] times a frame (it walks the heap's slots).
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go_at_null(texture: &ID3D12Resource, slot: u32, handle: u64, showed: &str, others: impl FnOnce() -> (usize, Vec<u32>)) {
    /// The walks of the heap a frame, and the lines since the start.
    const LET_GO_LOOKS: u64 = 8;
    const LET_GO_SAID: u64 = 4000;
    static LOOKS: Mutex<(u64, u64)> = Mutex::new((u64::MAX, 0));
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let raw = texture.as_raw() as usize;
    let frame = crate::frame::current();
    // (The slot's reference and the caller's.)
    let beside = references(texture).saturating_sub(2);
    // SAFETY: a plain query of a live texture.
    let d = unsafe { texture.GetDesc() };
    let shape = format!(
        "{}x{}x{} levels={} format={} flags={:#x}",
        d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0
    );
    let slots = if beside == 0 {
        "none looked for".to_string()
    } else {
        let look = {
            let mut looks = LOOKS.lock().unwrap_or_else(|e| e.into_inner());
            if looks.0 != frame {
                *looks = (frame, 0);
            }
            looks.1 += 1;
            looks.1 <= LET_GO_LOOKS
        };
        if look {
            let (n, first) = others();
            format!("{n} {first:?}")
        } else {
            "not looked for (the frame's walks are spent)".to_string()
        }
    };
    let said = format!(
        "slot {slot} at {handle:#x}, frame {frame}, {shape}, object {raw:#x}; it showed {showed}; references beside the slot's {beside} (other slots of the heap, lists, staged views, the texture's owner); other slots that keep it: {slots}"
    );
    let first = {
        let mut let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
        let map = let_go.get_or_insert_with(Default::default);
        let first = map.insert(raw, said.clone()).is_none();
        LET_GO_N.store(map.len(), Ordering::Relaxed);
        first
    };
    if SAID.fetch_add(1, Ordering::Relaxed) < LET_GO_SAID {
        tracing::trace!("freed view slots: a held slot's null lets go of a host texture{}: {said}", if first { "" } else { " (let go by another such null before)" });
    }
    if first {
        name(texture, || format!("let go at null: slot {slot} frame {frame} {shape}"));
        Gone::attach_as(texture, &LET_GO_KEY, LET_GO_WHAT, said);
    }
}

/// Diagnostics ([`LET_GO`]): host slot `slot` is made of `texture`; said
/// if a held slot's null let go of that texture and the host has not
/// destroyed it since.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_after_let_go(texture: &ID3D12Resource, slot: u32, by: &str) {
    if LET_GO_N.load(Ordering::Relaxed) == 0 {
        return;
    }
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(said) = let_go.as_ref().and_then(|map| map.get(&(texture.as_raw() as usize)))
        && SAID.fetch_add(1, Ordering::Relaxed) < 400
    {
        tracing::debug!(
            "freed view slots: slot {slot} is made ({by}) of a host texture a held slot's null let go of (frame {}): {said}",
            crate::frame::current()
        );
    }
}

/// Raw resources (including cast twins) can outlive their HostTexture.
/// Even a typeless resource needs the corresponding flag for an RTV or DSV.
fn invalidate_retired_target(desc: &D3D12_RESOURCE_DESC, epoch: &AtomicU64) {
    let targets = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    if (desc.Flags & targets) != D3D12_RESOURCE_FLAG_NONE {
        epoch.fetch_add(1, Ordering::Release);
    }
}

fn retired_desc(resource: &ID3D12Resource) -> D3D12_RESOURCE_DESC {
    // SAFETY: the retiring reference still owns the resource.
    unsafe { resource.GetDesc() }
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    let Some(object) = sweepfree::capture(object) else { return };
    let started = started();
    if started > finished() {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        // The last flight can finish between the first check and the lock.
        // Its bury pass either sees this entry or already published FINISHED.
        if started > finished() {
            RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
            retired.push((started, Retired(Box::new(object))));
            return;
        }
    }
    RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
    if crate::renderopt::release_held()
        && std::any::TypeId::of::<T>() == std::any::TypeId::of::<ID3D12Resource>()
    {
        drop_retired([Retired(Box::new(object))]);
    } else {
        if let Some(resource) = (&object as &dyn std::any::Any).downcast_ref::<ID3D12Resource>() {
            invalidate_retired_target(&retired_desc(resource), &TARGET_VIEW_EPOCH);
        }
        drop(object);
    }
}

/// Drops what waited for submissions up to `finished`.
fn bury(finished: u64) {
    sweepfree::bury(finished);
    let done: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            return;
        }
        let (done, keep) = std::mem::take(&mut *retired)
            .into_iter()
            .partition(|(at, _)| *at <= finished);
        *retired = keep;
        done
    };
    drop_retired(done.into_iter().map(|(_, object)| object));
}

/// Called after the submission tags for these objects have completed.
/// Wrapped textures invalidate on Drop. Retire any new raw target separately
/// so it is checked before the COM pointer can be reused, including in a sweep.
fn drop_retired(objects: impl IntoIterator<Item = Retired>) {
    let resources = objects.into_iter().filter_map(|object| {
        let resource = *object.0.downcast::<ID3D12Resource>().ok()?;
        let desc = retired_desc(&resource);
        Some((resource, desc))
    });
    retire_raw(
        resources,
        &TARGET_VIEW_EPOCH,
        crate::renderopt::Reaped::new,
        crate::renderopt::release_held().then_some(crate::renderopt::reap),
    );
}

/// Invalidate every raw target before handoff, even if the worker
/// cannot start or its backlog is full and the batch drops here.
fn retire_raw<R, T>(
    resources: impl IntoIterator<Item = (R, D3D12_RESOURCE_DESC)>,
    epoch: &AtomicU64,
    prepare: impl Fn(R, &D3D12_RESOURCE_DESC) -> T,
    reap: Option<impl FnOnce(Vec<T>)>,
) {
    let mut items = Vec::new();
    for (resource, desc) in resources {
        invalidate_retired_target(&desc, epoch);
        if reap.is_some() {
            items.push(prepare(resource, &desc));
        }
    }
    if let Some(reap) = reap && !items.is_empty() {
        reap(items);
    }
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline creations and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses, in three runs, each came within 5 ms of a
/// pipeline creation that no line of the log tied to them.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]).
pub(crate) fn trail(what: impl FnOnce() -> String) {
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What the submitting thread is doing now and for how long (the stall
/// observer's report, `crate::stall::say`).
pub(crate) fn submitting_now() -> String {
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions",
        1 => "preparing a submission",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote",
    };
    format!(
        "the submitting thread is {phase} (of {} lists) for {:.1} ms",
        SUBMITTING[1].load(Ordering::Relaxed),
        now_us().saturating_sub(SUBMITTING[2].load(Ordering::Relaxed)) as f64 / 1000.0
    )
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline creations running,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = SUBMITTING[0].load(Ordering::Relaxed);
    // Submissions sent ahead ([`late`]) run on the card whatever the
    // submitting thread is doing.
    let open = STARTED.load(Ordering::Relaxed).saturating_sub(FINISHED.load(Ordering::Relaxed));
    let card = match (phase, open) {
        (2, _) => String::new(),
        (_, 0) => " (nothing of ours was running on the card)".to_owned(),
        (_, n) => format!(" ({n} submissions started and not finished)"),
    };
    let phase = match phase {
        0 => "between submissions",
        1 => "preparing a submission",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote",
    };
    let mut text = format!(
        "the submitting thread was {phase}{card}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed. Then the flights still in the line, with their
/// lists' pipelines (those the relay took out of it to land are said
/// where it finds the removal, [`Host::relay_land`]); not waited for if
/// another thread holds the line.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("device removal: {}", removal_context());
    let line = match LINE.try_lock() {
        Ok(line) => line,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            tracing::error!("device removal: the line of flights sent ahead was held by another thread; its flights are not said");
            return;
        }
    };
    let flights = flights_of(&line);
    if !flights.is_empty() {
        say_flights(&flights, "in the line at the removal", 0, true);
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued on either
/// host queue; how much of that while the thread that holds the submission
/// lock was working (the card idle behind us: preparing and copying back
/// are done with the card standing); how long that thread stood waiting for
/// the card; how long both host queues had something of ours to run with
/// neither standing at a wait for the other (the card could run both); and
/// per queue how long it stood at a wait for the other ([`card_clock_held`]).
///
/// Every send of lists to a queue is followed by a signal on a fence of the
/// clock's own for that queue ([`Host::card_sent`]). A thread of the clock
/// per queue waits for the newest signal on it and notes the moment the
/// card reached it with nothing newer sent; the next send to that queue
/// ends that queue's idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    /// A fence per host queue.
    fences: [ID3D12Fence; 2],
    /// The host's own fence per host queue ([`Host::fences`]), which a
    /// queue's wait for the other names.
    host: [ID3D12Fence; 2],
    state: Mutex<ClockState>,
    /// Per queue: a signal was sent.
    sent: [std::sync::Condvar; 2],
    /// Per queue: a wait for the other queue was put on it.
    waits: [std::sync::Condvar; 2],
}

/// [`CardClock`]'s state.
struct ClockState {
    /// Signals sent so far on each queue's fence.
    sent: [u64; 2],
    /// Per queue, since when the card has reached its last signal (`None`
    /// while something sent to it is not run).
    idle: [Option<std::time::Instant>; 2],
    /// While both are idle: since when, and what [`worked`] said then.
    none: Option<(std::time::Instant, u64)>,
    /// Per queue, the waits for the other queue put on it and not yet
    /// watched, oldest first: the signals sent on its fence before the
    /// wait, and the value of the other queue's host fence it waits for.
    waits: [std::collections::VecDeque<(u64, u64)>; 2],
    /// Per queue, while it stands at a wait for the other queue (what was
    /// sent to it before the wait has run, the other has not reached the
    /// wait's value): since when.
    held: [Option<std::time::Instant>; 2],
    /// While both have something sent and not run and neither stands at a
    /// wait for the other: since when.
    both: Option<std::time::Instant>,
}

/// After a change of a queue's idle or held time: starts or ends the
/// stretch in which both queues run something ([`ClockState::both`]).
fn clock_both(state: &mut ClockState) {
    let on = (0..2).all(|q| state.idle[q].is_none() && state.held[q].is_none());
    if on {
        state.both.get_or_insert_with(std::time::Instant::now);
    } else if let Some(since) = state.both.take() {
        CARD_CLOCK_US[3].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// The clock's second thread for host queue `queue`: for each wait for the
/// other queue put on it, in order, notes from when the queue stands at
/// the wait (what was sent before it has run) until the other queue has
/// reached the wait's value.
fn card_clock_held(clock: &'static CardClock, queue: usize) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let reached = |fence: &ID3D12Fence, value: u64| {
        // SAFETY: a plain query; the fence and this thread's event.
        unsafe {
            if fence.GetCompletedValue() < value && fence.SetEventOnCompletion(value, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
    };
    let other = crate::queues::other(queue);
    loop {
        let (before, value) = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            loop {
                if let Some(wait) = state.waits[queue].pop_front() {
                    break wait;
                }
                state = clock.waits[queue].wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        reached(&clock.fences[queue], before);
        // SAFETY: a plain query.
        if unsafe { clock.host[other].GetCompletedValue() } >= value {
            continue;
        }
        {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            state.held[queue] = Some(std::time::Instant::now());
            clock_both(&mut state);
        }
        reached(&clock.host[other], value);
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(since) = state.held[queue].take() {
            CARD_CLOCK_US[4 + queue].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        clock_both(&mut state);
    }
}

// SAFETY: fences (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread for host queue `queue`: waits for the newest signal
/// sent to it and notes when the card got there with nothing newer behind
/// it.
fn card_clock_watch(clock: &'static CardClock, queue: usize) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let other = crate::queues::other(queue);
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            while state.sent[queue] == seen {
                state = clock.sent[queue].wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.sent[queue]
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fences[queue].SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.sent[queue] == target && state.idle[queue].is_none() {
            let now = std::time::Instant::now();
            state.idle[queue] = Some(now);
            clock_both(&mut state);
            if state.idle[other].is_some() {
                state.none = Some((now, worked()));
            }
        }
    }
}

/// Presents sent ahead ([`late`]), since the last frame-rate line: how many
/// earlier ones the card had not finished at each, how long the swap
/// chain's `Present` took, and how long after that call the present's own
/// flight landed (the card had copied the frame to the back buffer). For
/// the question of how far the title's frames run ahead of the picture.
#[derive(Default)]
struct PresentsAhead {
    /// Presents in the air by the submission they flew as, and when their
    /// `Present` returned.
    flying: std::collections::VecDeque<(u64, std::time::Instant)>,
    presents: u64,
    /// Earlier presents in the air at a present: summed, the most.
    air: (u64, u64),
    /// `Present` calls, microseconds: summed, the longest.
    call: (u64, u64),
    /// From `Present` returning to the flight landing, microseconds:
    /// landings, summed, the longest.
    land: (u64, u64, u64),
}

static PRESENTS_AHEAD: Mutex<Option<PresentsAhead>> = Mutex::new(None);

fn presents_ahead() -> std::sync::MutexGuard<'static, Option<PresentsAhead>> {
    PRESENTS_AHEAD.lock().unwrap_or_else(|e| e.into_inner())
}

/// A present sent ahead as submission `flown`, with `air` earlier ones not
/// finished, whose `Present` took `call`.
fn present_ahead(flown: u64, air: u64, call: std::time::Duration) {
    let mut p = presents_ahead();
    let p = p.get_or_insert_with(PresentsAhead::default);
    let us = call.as_micros() as u64;
    p.presents += 1;
    p.air = (p.air.0 + air, p.air.1.max(air));
    p.call = (p.call.0 + us, p.call.1.max(us));
    p.flying.push_back((flown, std::time::Instant::now()));
}

/// Submissions up to `last` have landed: the presents among them.
fn presents_landed(last: u64) {
    let mut p = presents_ahead();
    let Some(p) = p.as_mut() else { return };
    while let Some(&(flown, since)) = p.flying.front() {
        if flown > last {
            break;
        }
        p.flying.pop_front();
        let us = since.elapsed().as_micros() as u64;
        p.land = (p.land.0 + 1, p.land.1 + us, p.land.2.max(us));
    }
}

/// For the frame-rate line: [`PresentsAhead`].
fn presents_ahead_line() {
    let mut p = presents_ahead();
    let Some(p) = p.as_mut() else { return };
    if p.presents == 0 {
        return;
    }
    let n = p.presents as f64;
    tracing::debug!(
        "presents sent ahead: {} since the last line; earlier presents the card had not finished at each: {:.2} on \
         average, {} at most; the swap chain's Present call {:.2} ms on average, {:.1} ms the longest; from that call \
         to the present's flight landing {:.1} ms on average, {:.1} ms the longest ({} landed)",
        p.presents,
        p.air.0 as f64 / n,
        p.air.1,
        p.call.0 as f64 / n / 1000.0,
        p.call.1 as f64 / 1000.0,
        if p.land.0 == 0 { 0.0 } else { p.land.1 as f64 / p.land.0 as f64 / 1000.0 },
        p.land.2 as f64 / 1000.0,
        p.land.0,
    );
    (p.presents, p.air, p.call, p.land) = (0, (0, 0), (0, 0), (0, 0, 0));
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time. Returns the card's busy share by this count, in percent.
fn card_clock_line(frames: f64, ms: f64) -> f64 {
    let [idle, behind, stood, both, graphics, compute] =
        CARD_CLOCK_US.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    let busy = if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 };
    tracing::debug!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms; both host queues had \
         something of ours to run, neither standing at a wait for the other, {both:.1} ms; standing at a wait for \
         the other queue: the graphics queue {graphics:.1} ms, the compute queue {compute:.1} ms",
        busy
    );
    busy
}

/// Of the preparing: title memory copies (microseconds, bytes), since the
/// last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of one run,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second list, for its prelude or its list
/// behind, made when it first needs one, [`HostList::prelude`]); and, in
/// diagnostics builds, the bytes the process's private memory grew by while
/// lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in one run, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in one run: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (around the making of lists).
#[cfg(feature = "diagnostics")]
pub(crate) fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// The process's private memory that is in the PC's physical memory (the
/// performance panel's RAM row). The private bytes are not that on
/// Windows: they count every page committed, touched or not, and whatever
/// else the system charges to the process's commit. Windows reports the
/// private working set in the longer form of the counters
/// (`PROCESS_MEMORY_COUNTERS_EX2`, Windows 10 22H2 on); a system that
/// fills only the short form leaves the field 0, or refuses the longer
/// one, and the private bytes stand in: an older Windows, and Wine, whose
/// private bytes are the anonymous memory resident or swapped out, so the
/// same thing already.
pub(crate) fn private_resident() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    /// `PROCESS_MEMORY_COUNTERS_EX2`: `cb`, the page faults, six sizes
    /// (the working set's and the quotas'), `PagefileUsage`, its peak and
    /// `PrivateUsage`, `PrivateWorkingSetSize`, `SharedCommitUsage`.
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        _page_faults: u32,
        _before: [usize; 6],
        pagefile: usize,
        _between: [usize; 2],
        private_working_set: usize,
        _shared_commit: u64,
    }
    let mut c = Counters { cb: size_of::<Counters>() as u32, ..Default::default() };
    // SAFETY: our own process; the structure begins as the short form does
    // and `cb` says its whole size, which is what the call may fill.
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) } != 0;
    if filled && c.private_working_set != 0 {
        return c.private_working_set as u64;
    }
    // The short form, which every system fills.
    c = Counters { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: as above; the short form is the structure's beginning, up
    // to the peak of `PagefileUsage`.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
    c.pagefile as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// What the runtime prints with the diagnostics report, after the GPU side's
/// lines (`larp-hle`: the storage module's counts, the settings
/// manager's update), in the order they were added.
static ON_REPORT: Mutex<Vec<fn()>> = Mutex::new(Vec::new());

/// Adds to what the runtime prints with each diagnostics report.
pub fn on_report(report: fn()) {
    ON_REPORT.lock().unwrap_or_else(|e| e.into_inner()).push(report);
}

/// What the runtime prints with each report in every build, release too
/// (`larp-hle` gameinput's line).
static ON_EVERY_REPORT: OnceLock<fn()> = OnceLock::new();

/// Sets what the runtime prints with each report, in every build.
pub fn on_every_report(report: fn()) {
    let _ = ON_EVERY_REPORT.set(report);
}

/// What each of the layer's threads that does a frame's work beside the
/// title's threads calls first (`larp-hle`'s placement: binds it where
/// the title's threads run).
static ON_FRAME_THREAD: OnceLock<fn()> = OnceLock::new();

/// Sets what each of the layer's frame threads calls first.
pub fn on_frame_thread(start: fn()) {
    let _ = ON_FRAME_THREAD.set(start);
}

static ON_BACKGROUND_THREAD: OnceLock<fn(bool)> = OnceLock::new();
static FRAME_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// Scheduling and hitch counters adapted from recompdev/tequila v0.1.0
// (GPL-3.0). Keep the callbacks here so the GPU crate stays independent of HLE.
/// Sets what background worker threads call to bind (`true`) or unbind (`false`)
/// onto non-frame cores (E-cores on Intel hybrid CPUs).
pub fn on_background_thread(bind: fn(bool)) {
    let _ = ON_BACKGROUND_THREAD.set(bind);
}

/// Records the number of logical processors bound to title/frame threads.
pub fn set_frame_threads(count: usize) {
    FRAME_THREADS.store(count, Ordering::Relaxed);
}

/// Effective logical processor count for title/frame threads (`<=12T` guards use
/// this so 6P+8E hybrid CPUs pinned to 12 P-core threads get 6-core protections).
pub(crate) fn effective_frame_threads() -> usize {
    let bound = FRAME_THREADS.load(Ordering::Relaxed);
    if bound > 0 {
        bound
    } else {
        std::thread::available_parallelism().map_or(8, |n| n.get())
    }
}

/// Binds (`ecores_only = true`) or unbinds (`false`) the current background
/// worker thread onto non-frame cores (E-cores on Intel hybrid CPUs).
pub(crate) fn background_thread(ecores_only: bool) {
    if let Some(bind) = ON_BACKGROUND_THREAD.get() {
        bind(ecores_only);
    }
}

/// Opts the current thread out of Windows 11 EcoQoS execution-speed throttling.
pub(crate) fn disable_thread_power_throttling() {
    // SAFETY: plain call on our own thread; `state` outlives the call.
    unsafe {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
            THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE,
            ThreadPowerThrottling,
        };
        let state = THREAD_POWER_THROTTLING_STATE {
            Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        let _ = SetThreadInformation(
            GetCurrentThread(),
            ThreadPowerThrottling,
            (&raw const state).cast(),
            size_of_val(&state) as u32,
        );
    }
}

/// Per-frame microsecond breakdown slots for hitch diagnostics (`LARP_HITCH_MS`).
pub(crate) const HITCH_PRESENT: usize = 0;
pub(crate) const HITCH_DLSSFG: usize = 1;
pub(crate) const HITCH_PREP: usize = 2;
pub(crate) const HITCH_PRE_PREP: usize = 3;
pub(crate) const HITCH_GPU_WAIT: usize = 4;
pub(crate) const HITCH_THIN_WAIT: usize = 5;
pub(crate) const HITCH_REFLEX: usize = 6;
pub(crate) const HITCH_FRAME_WAIT: usize = 7;
pub(crate) const HITCH_HEAPFEED: usize = 8;
pub(crate) const HITCH_PSO_WAIT: usize = 9;
static HITCH_US: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
static HITCH_DRAWN_PREV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn note_hitch_us(slot: usize, us: u64) {
    if us > 0 && hitch_threshold_us() != 0 {
        HITCH_US[slot].fetch_add(us, Ordering::Relaxed);
    }
}

fn hitch_threshold_us() -> u64 {
    static THRESH: OnceLock<u64> = OnceLock::new();
    *THRESH.get_or_init(|| {
        std::env::var("LARP_HITCH_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(65)
            .saturating_mul(1000)
    })
}

/// Called first by each of the layer's frame threads: the relay, its
/// helper and the lander, the memory value watcher, the shadow refresh
/// workers, the texture thread, the frame pacer. The layer's other
/// threads (pipeline compiles, writers, watchers, the window) do not call
/// it.
pub(crate) fn frame_thread() {
    if let Some(start) = ON_FRAME_THREAD.get() {
        start();
    }
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`LARP_D3D12_DEBUG=1` names
/// the command, on a D3D12 that has the layer).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    let mut removed = false;
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            removed = true;
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; no debug layer messages (LARP_D3D12_DEBUG=1, where the D3D12 has the layer; \
                 vkd3d-proton has none, and reports a fault in its own log with VKD3D_CONFIG=fault and \
                 VKD3D_DEBUG=err)",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // The card driver's dump of the fault, if Aftermath is on: written by
    // a thread of the driver's, which the end of the process would cut off.
    #[cfg(feature = "aftermath")]
    if removed {
        crate::aftermath::wait_dump();
    }
    // vkd3d-proton marks the device removed before it writes its fault
    // report (`device.c`, `d3d12_device_report_fault`). On NVIDIA Linux
    // `vkDeviceWaitIdle` can block up to ~16 s until the driver timeout
    // confirms `VK_ERROR_DEVICE_LOST`, so wait long enough for breadcrumbs
    // and fault output to flush (default 25 s; override via `LARP_FAULT_WAIT_SECS`).
    if removed && let Some(config) = vkd3d_reports_faults() {
        let wait_secs = vkd3d_fault_wait_secs();
        if wait_secs > 0 {
            tracing::error!(
                "device removal: the process ends in {wait_secs} s, after vkd3d-proton's fault report (VKD3D_CONFIG={config})"
            );
            std::thread::sleep(std::time::Duration::from_secs(wait_secs));
        }
    }
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

/// `VKD3D_CONFIG`, if it asks vkd3d-proton for its fault report or its
/// breadcrumbs (`fault`, `breadcrumbs`, `breadcrumbs_sync`,
/// `breadcrumbs_trace`: whole names between commas or semicolons, as it
/// reads them).
fn vkd3d_reports_faults() -> Option<String> {
    let config = std::env::var("VKD3D_CONFIG").ok()?;
    config
        .split([',', ';'])
        .any(|o| o == "fault" || o == "breadcrumbs" || o == "breadcrumbs_sync" || o == "breadcrumbs_trace")
        .then_some(config)
}

fn parse_fault_wait_secs(asked: Option<&str>) -> u64 {
    asked
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(45)
        .min(120)
}

fn vkd3d_fault_wait_secs() -> u64 {
    parse_fault_wait_secs(std::env::var("LARP_FAULT_WAIT_SECS").ok().as_deref())
}

// Retain the first initialization failure. Optional consumers may decline
// GPU work, but the title cannot run its mandatory texture readbacks.
static HOST: OnceLock<Result<Host, String>> = OnceLock::new();

#[cfg(test)]
pub(crate) fn hardware_host_attempted() -> bool {
    HOST.get().is_some()
}

/// Offline translation may apply replacements without ever creating a GPU.
pub(crate) fn shadow_od() -> bool {
    HOST.get().and_then(|h| h.as_ref().ok()).is_some_and(|host| host.shadow_od)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HostUse {
    Gameplay,
    ShaderPreparation,
}

impl HostUse {
    fn needs_streamline(self, xess_fg: bool) -> bool {
        self == Self::Gameplay && !xess_fg
    }
}

#[test]
fn only_gameplay_without_xess_fg_loads_streamline() {
    assert!(HostUse::Gameplay.needs_streamline(false));
    assert!(!HostUse::Gameplay.needs_streamline(true));
    assert!(!HostUse::ShaderPreparation.needs_streamline(false));
    assert!(!HostUse::ShaderPreparation.needs_streamline(true));
}

/// Offline commands own their process. Select the same device before probing
/// cache limits, without loading presentation plugins or their interposers.
pub(crate) fn offline_host() -> Result<&'static Host, &'static str> {
    host_for(HostUse::ShaderPreparation)
}

/// The host GPU, created on first use. Optional hooks can probe this.
pub(crate) fn host() -> Option<&'static Host> {
    host_for(HostUse::Gameplay).ok()
}

/// Called before starting title code, after the usual upscaler probes.
/// Reuse their device or original failure without retrying initialization.
pub fn require_gameplay_device() -> Result<(), &'static str> {
    host_for(HostUse::Gameplay)?;
    static PREWARMED: std::sync::Once = std::sync::Once::new();
    PREWARMED.call_once(|| {
        crate::query::prewarm(8);
        crate::detile_gpu::prewarm();
    });
    Ok(())
}

struct DeviceFailure {
    error: windows::core::Error,
    missing_barriers: bool,
}

impl From<windows::core::Error> for DeviceFailure {
    fn from(error: windows::core::Error) -> Self {
        Self { error, missing_barriers: false }
    }
}

impl DeviceFailure {
    // A bad process-wide Agility SDK configuration remains actionable even
    // if the next adapter fails a separate feature check. A usable adapter
    // still wins over any previous errors.
    fn remember(self, last: &mut Option<Self>) {
        if !last.as_ref().is_some_and(|e| e.error.code().0 as u32 == 0x887e_0003) {
            *last = Some(self);
        }
    }

    fn startup_message(&self) -> String {
        match self.error.code().0 as u32 {
            0x887e_0003 => "The D3D12 SDK version configuration of the host exe is invalid. (0x887E0003)".into(),
            0x887a_0004 if self.missing_barriers =>
                "VODKA requires Direct3D 12 enhanced barriers (0x887A0004).".into(),
            code => format!("VODKA could not initialize Direct3D 12 (0x{code:08X})."),
        }
    }
}

fn host_for(usage: HostUse) -> Result<&'static Host, &'static str> {
    initialize_once(&HOST, || {
        let host = create(usage)?;
        if usage == HostUse::Gameplay {
            sample_shadow_ram(false);
        }
        Ok(host)
    })
}

fn initialize_once<T>(
    slot: &OnceLock<Result<T, String>>,
    initialize: impl FnOnce() -> Result<T, DeviceFailure>,
) -> Result<&T, &str> {
    slot.get_or_init(|| {
        initialize().map_err(|e| {
            tracing::error!(error = %e.error, "host device: no D3D12 device; command lists will not run");
            e.startup_message()
        })
    })
    .as_ref()
    .map_err(String::as_str)
}

#[cfg(test)]
mod device_startup_tests {
    use super::*;

    fn failure(code: u32) -> DeviceFailure {
        windows::core::Error::from_hresult(windows::core::HRESULT(code as i32)).into()
    }

    #[test]
    fn optional_probe_cannot_hide_the_first_failure_or_retry_the_device() {
        let slot = OnceLock::<Result<(), String>>::new();
        assert!(initialize_once(&slot, || Err(failure(0x8000_4005))).ok().is_none());
        let required = initialize_once(&slot, || panic!("retried failed device creation"));
        assert_eq!(required, Err("VODKA could not initialize Direct3D 12 (0x80004005)."));
    }

    #[test]
    fn only_the_feature_check_diagnoses_missing_barriers() {
        let mut unsupported = failure(0x887a_0004);
        assert_eq!(unsupported.startup_message(), "VODKA could not initialize Direct3D 12 (0x887A0004).");
        unsupported.missing_barriers = true;
        assert_eq!(unsupported.startup_message(), "VODKA requires Direct3D 12 enhanced barriers (0x887A0004).");
        assert_eq!(
            failure(0x887e_0003).startup_message(),
            "The D3D12 SDK version configuration of the host exe is invalid. (0x887E0003)"
        );
    }

    #[test]
    fn a_failed_feature_query_is_not_an_unsupported_feature() {
        let failed = check_barrier_support(Err(failure(0x8000_4005).error)).err().unwrap();
        assert!(!failed.missing_barriers);
        assert_eq!(failed.error.code().0 as u32, 0x8000_4005);
        assert!(check_barrier_support(Ok(false)).err().unwrap().missing_barriers);
        assert!(check_barrier_support(Ok(true)).is_ok());
    }

    #[test]
    fn a_later_adapter_rejection_preserves_the_sdk_failure() {
        let mut last = None;
        for code in [0x8000_4005, 0x887e_0003, 0x887a_0004] {
            failure(code).remember(&mut last);
        }
        assert_eq!(last.unwrap().error.code().0 as u32, 0x887e_0003);
    }

    #[test]
    fn successful_optional_probe_reuses_the_device() {
        let slot = OnceLock::new();
        let probe = initialize_once(&slot, || Ok(42)).unwrap();
        let required = initialize_once(&slot, || panic!("created a second device")).unwrap();
        assert!(std::ptr::eq(probe, required));
    }
}

// Reject WARP even when a driver reports it without the software flag.
fn hardware_adapter(desc: &DXGI_ADAPTER_DESC1) -> bool {
    desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0
        && (desc.VendorId, desc.DeviceId) != (0x1414, 0x8c)
}

type SelectedDevice = (ID3D12Device, IDXGIAdapter1, DXGI_ADAPTER_DESC1);

/// Use the launcher's high-performance ordering. Older DXGI and some
/// Wine versions only provide EnumAdapters1, in display order. Prefer
/// dedicated memory there, and keep a usable UMA device as a fallback.
fn select_device(usage: HostUse) -> Result<SelectedDevice, DeviceFailure> {
    // SAFETY: each interface and descriptor is returned by this factory.
    let factory = unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))? };
    let preferred = factory.cast::<IDXGIFactory6>().ok();
    let enumerate = |high: bool| {
        (0..)
            .map_while(|index| unsafe {
                if let Some(f) = preferred.as_ref().filter(|_| high) {
                    f.EnumAdapterByGpuPreference::<IDXGIAdapter1>(index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE).ok()
                } else {
                    factory.EnumAdapters1(index).ok()
                }
            })
            .filter_map(|adapter| {
                // SAFETY: a live adapter from the enumeration above.
                let desc = unsafe { adapter.GetDesc1() }.ok()?;
                hardware_adapter(&desc).then_some((adapter, desc))
            })
            .collect::<Vec<_>>()
    };
    let mut adapters = if preferred.is_some() { enumerate(true) } else { Vec::new() };
    if adapters.is_empty() {
        adapters = enumerate(false);
        adapters.sort_by_key(|(_, desc)| std::cmp::Reverse(desc.DedicatedVideoMemory));
    }

    let mut last_error = None;
    let usable = adapters.into_iter().filter_map(|(adapter, desc)| {
        match checked_device(&adapter, desc.VendorId, usage) {
            Ok((device, integrated)) => Some(((device, adapter, desc), integrated)),
            Err(error) => {
                tracing::warn!(vendor = desc.VendorId, device = desc.DeviceId, error = %error.error, "host device: skipping unsupported adapter");
                error.remember(&mut last_error);
                None
            }
        }
    });
    prefer_discrete(usable).ok_or_else(|| {
        last_error.unwrap_or_else(|| windows::core::Error::new(DXGI_ERROR_UNSUPPORTED, "no D3D12 hardware adapter").into())
    })
}

/// Keep the first usable integrated GPU only if no discrete one works.
/// Stop creating devices as soon as a discrete one passes the checks.
fn prefer_discrete<T>(usable: impl IntoIterator<Item = (T, bool)>) -> Option<T> {
    let mut uma = None;
    for (candidate, integrated) in usable {
        if !integrated {
            return Some(candidate);
        }
        uma.get_or_insert(candidate);
    }
    uma
}

#[test]
fn hybrid_adapter_selection_prefers_discrete_and_preserves_dxgi_order() {
    let amd_igpu = (0x1002, true);
    let nvidia = (0x10de, false);
    let radeon = (0x1002, false);
    assert_eq!(prefer_discrete([amd_igpu, nvidia]), Some(0x10de));
    assert_eq!(prefer_discrete([radeon, nvidia]), Some(0x1002));
    assert_eq!(prefer_discrete([nvidia, radeon]), Some(0x10de));
    assert_eq!(prefer_discrete([amd_igpu]), Some(0x1002));
    assert_eq!(prefer_discrete::<u32>([]), None);
}

fn checked_device(
    adapter: &IDXGIAdapter1,
    vendor: u32,
    usage: HostUse,
) -> Result<(ID3D12Device, bool), DeviceFailure> {
    if vendor == 0x10de {
        // NVIDIA's interposers and profile must be ready before its device.
        static PREPARE: std::sync::Once = std::sync::Once::new();
        PREPARE.call_once(|| {
            if usage == HostUse::Gameplay {
                crate::streamline::load_mfg_unlocker();
                crate::streamline::load_dlss_int8();
            }
            #[cfg(feature = "aftermath")]
            crate::aftermath::enable();
            crate::nvprofile::apply();
        });
    }
    // SAFETY: a hardware adapter and feature buffers of the indicated sizes.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
            .inspect_err(|error| tracing::warn!(%error, "host device: D3D12CreateDevice failed"))?;
        let device = device.ok_or_else(windows::core::Error::empty)?;
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
        device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
            .inspect_err(|error| tracing::warn!(%error, "host device: shader model query failed"))?;
        if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
            return Err(windows::core::Error::new(DXGI_ERROR_UNSUPPORTED, "host device requires Shader Model 6.6").into());
        }
        enhanced_barriers(&device)?;
        let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE1::default();
        let integrated = device
            .CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, (&raw mut arch).cast(), size_of_val(&arch) as u32)
            .is_ok() && arch.UMA.as_bool();
        Ok((device, integrated))
    }
}

// Bypass the process-wide host and its high-performance adapter preference.
// Check the vendor before checked_device can run any vendor-specific setup.
#[cfg(all(test, windows))]
pub(crate) fn amd_test_device() -> windows::core::Result<ID3D12Device> {
    // SAFETY: DXGI owns the enumerated adapters. Each feature query writes
    // the matching structure, for node zero on the selected device.
    unsafe {
        let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?;
        for index in 0.. {
            let adapter = match factory.EnumAdapters1(index) {
                Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
                result => result?,
            };
            let desc = adapter.GetDesc1()?;
            if desc.VendorId != 0x1002
                || !hardware_adapter(&desc)
                || desc.Flags & DXGI_ADAPTER_FLAG_REMOTE.0 as u32 != 0
            {
                continue;
            }
            let name = String::from_utf16_lossy(&desc.Description);
            eprintln!(
                "DXGI[{index}] {} {:#06x}:{:#06x}, dedicated {} MiB, shared {} MiB, {:?}",
                name.trim_end_matches('\0'),
                desc.VendorId,
                desc.DeviceId,
                desc.DedicatedVideoMemory >> 20,
                desc.SharedSystemMemory >> 20,
                desc.AdapterLuid
            );
            let (device, integrated) =
                checked_device(&adapter, desc.VendorId, HostUse::ShaderPreparation).map_err(|e| e.error)?;
            assert_eq!(device.GetAdapterLuid(), desc.AdapterLuid);
            let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE1::default();
            let mut rt = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
            let mut mesh = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            device.CheckFeatureSupport(
                D3D12_FEATURE_ARCHITECTURE1,
                (&raw mut arch).cast(),
                size_of_val(&arch) as u32,
            )?;
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut rt).cast(),
                size_of_val(&rt) as u32,
            )?;
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut mesh).cast(),
                size_of_val(&mesh) as u32,
            )?;
            assert_eq!(integrated, arch.UMA.as_bool());
            eprintln!(
                "Passed FL 12.0, SM 6.6, enhanced barriers, Device10 and CommandList7 checks; \
                 UMA={integrated}, cache-coherent UMA={}, DXR tier={}.{}, mesh shaders={}",
                arch.CacheCoherentUMA.as_bool(),
                rt.RaytracingTier.0 / 10,
                rt.RaytracingTier.0 % 10,
                mesh.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
            );
            return Ok(device);
        }
    }
    Err(windows::core::Error::new(
        DXGI_ERROR_NOT_FOUND,
        "no local AMD hardware adapter",
    ))
}

#[test]
#[ignore = "requires a D3D12 device with WriteBufferImmediate"]
fn indirect_budget_only_maps_counters_for_diagnostics() {
    let device = host().expect("D3D12 host");
    let list = device.new_list().expect("open list");
    let submit = || {
        let queue = crate::queues::GRAPHICS;
        let previous = device.signalled[queue].load(Ordering::Acquire);
        device.execute(&[&list]);
        // SAFETY: this host keeps its fence alive. execute waits for this list.
        let completed = unsafe { device.fences[queue].GetCompletedValue() };
        assert_ne!(completed, u64::MAX, "device removed");
        assert!(completed > previous, "the budget commands did not execute");
    };
    let address = list.budget_with_notes(false).expect("GPU budget");
    assert_ne!(address, 0);
    assert!(matches!(list.card_budget.get(), Some(Some(_))));
    assert_eq!(list.budget_with_notes(false), Some(address));
    assert!(list.deferred().budget_zeroed);
    assert!(list.budget.get().is_none());
    list.close();
    submit();
    submit(); // Each execution has to start in COMMON and clear the budget.
    list.reset();
    assert!(!list.deferred().budget_zeroed);
    assert_eq!(list.budget_with_notes(false), Some(address));
    assert!(list.budget.get().is_none());
    list.close();
    submit();
    list.reset();
    assert_eq!(list.budget_with_notes(true), Some(address));
    assert!(matches!(list.budget.get(), Some(Some(_))));
    assert!(list.deferred().budget_zeroed);
    list.close();
    submit();
}

#[test]
fn adapter_filter_rejects_software_and_accepts_both_hardware_vendors() {
    let mut desc = DXGI_ADAPTER_DESC1 { VendorId: 0x1002, ..Default::default() };
    assert!(hardware_adapter(&desc));
    desc.VendorId = 0x10de;
    assert!(hardware_adapter(&desc));
    desc.Flags = DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32;
    assert!(!hardware_adapter(&desc));
    desc.Flags = 0;
    desc.VendorId = 0x1414;
    desc.DeviceId = 0x8c;
    assert!(!hardware_adapter(&desc));
}

fn create(usage: HostUse) -> Result<Host, DeviceFailure> {
    // Before the device: vkd3d-proton reads its options when it is made.
    crate::pipeline::prepare_host();
    // And PIX's capture libraries hook its making.
    crate::pix::load();
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer under its switch, in every build: a fault that
        // shows only at a release build's frame times is looked for there.
        let debug = std::env::var_os("LARP_D3D12_DEBUG").is_some();
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "D3D12 debug layer: not available (LARP_D3D12_DEBUG)"),
            }
            // GPU-based validation (`LARP_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if std::env::var_os("LARP_D3D12_GBV").is_some()
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::debug!("D3D12 debug layer: GPU-based validation on (LARP_D3D12_GBV)");
            }
        }
        // Device-removed data (the command that faulted, the faulting
        // address), read when the device is removed. Said in the log either
        // way it goes, so a crash report shows whether it was on.
        if dred_hw_on() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            match D3D12GetDebugInterface(&mut dred).map(|()| dred) {
                Ok(Some(dred)) => {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    tracing::info!(
                        "device-removed data (DRED) on (LARP_D3D12_DRED): auto-breadcrumbs and page faults \
                         are recorded for a GPU crash's report, at a little GPU and CPU time"
                    );
                }
                Ok(None) => tracing::warn!(
                    "device-removed data (DRED): this D3D12 gave no settings (LARP_D3D12_DRED); a GPU crash's \
                     report will have no breadcrumbs or faulting address"
                ),
                Err(e) => tracing::warn!(
                    error = %e,
                    "device-removed data (DRED): not available from this D3D12 (LARP_D3D12_DRED); a GPU \
                     crash's report will have no breadcrumbs or faulting address"
                ),
            }
        }
        let (device, selected, desc) = select_device(usage)?;
        let adapter = selected.cast::<IDXGIAdapter3>().ok();
        let nvidia = desc.VendorId == 0x10de;
        let amd = desc.VendorId == 0x1002;
        let rdna2 = amd && larp_shader::emit::rdna2_device(desc.DeviceId);
        // Set these before any worker, heap probe, or translation cache key
        // is made (vodka-rdna 830c64b, 48f5910). The console DXGI shim
        // always reports AMD and is not the host's adapter.
        larp_shader::emit::set_host_nvidia(nvidia);
        larp_shader::emit::set_host_amd(amd);
        larp_shader::emit::set_host_rdna2(rdna2);
        let rx_9000 = larp_shader::emit::set_host_rx_9000(desc.VendorId, desc.DeviceId);
        if amd {
            crate::pipeline::set_glass_safe_device(desc.DeviceId);
        }
        let description = String::from_utf16_lossy(&desc.Description);
        let name = description.trim_end_matches('\0');
        let shadow_od = crate::shader_replace::needs_shadow_od(desc.VendorId, on_wine(), name, || {
            selected.CheckInterfaceSupport(&IDXGIDevice::IID).ok().map(|v| v as u64)
        });
        tracing::info!(
            name,
            vendor = format_args!("{:#06x}", desc.VendorId),
            device = format_args!("{:#06x}", desc.DeviceId),
            vram_mib = desc.DedicatedVideoMemory >> 20,
            rdna2,
            "host device: selected hardware adapter"
        );
        if nvidia {
            if usage.needs_streamline(crate::xefg::on()) {
                crate::streamline::init(&device);
            }
            #[cfg(feature = "aftermath")]
            crate::aftermath::initialize(&device);
        }
        // The runtime's background work (the driver compiling shaders again
        // on the "D3D Background Thread"s, for minutes after pipelines were
        // made or loaded) is left as it is: while those threads ran, the
        // same shot took 1,000-1,200 ms a frame, and 830-950 ms from the
        // moment they stopped (one run), but whether
        // the card is slower with the shaders it then keeps is not known.
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host device: wave lanes");
            larp_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let compute: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: crate::queues::compute_type(),
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let compute_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let copy_queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        })?;
        let copy_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let tiles_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        if nvidia && larp_shader::emit::host_float_bits() != 0 {
            tracing::info!(
                bits = larp_shader::emit::host_float_bits(),
                "NVIDIA float forms enabled (LARP_HOST_FLOAT: FMax/FMin, med3 clamp, legacy_mul)"
            );
        }
        if amd {
            tracing::info!(
                rdna2,
                rx_9000,
                bvh_fences = larp_shader::emit::bvh_fences_enabled(),
                heap_first_lane = larp_shader::emit::heap_first_lane_enabled(),
                coherent_views = larp_shader::emit::coherent_views_enabled(),
                no_live_quads = larp_shader::emit::no_live_quads(),
                kills_go_on = larp_shader::emit::kills_go_on_key().as_deref().unwrap_or("off"),
                shader_opt = larp_shader::emit::shader_opt(),
                classifier_uint = larp_shader::emit::classifier_uint(),
                "host device: AMD card, its workarounds are on"
            );
        }
        if let Some(programs) = larp_shader::emit::kills_go_on_elsewhere() {
            tracing::warn!(
                programs,
                "LARP_KILLS_GO_ON: not applied: it is for AMD cards, and this host is not one"
            );
        }
        let unread = larp_shader::emit::kills_go_on_unread();
        if !unread.is_empty() {
            tracing::warn!(
                ?unread,
                "LARP_KILLS_GO_ON: entries that are no 16-digit shader hash (nor all, nor 0); the value is read as unset unless all is in it"
            );
        }
        tracing::info!("host device: D3D12 device made");
        // Before anything else has a static sampler (larpcity/larp #1858 + #3431).
        crate::pipeline::samplers::prime(&device);
        Ok(Host {
            device,
            queues: [queue, compute],
            fences: [fence, compute_fence],
            submitted: Mutex::new([0; 2]),
            signalled: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            waited: Mutex::new([0; 2]),
            ordered: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            sends_made: std::sync::atomic::AtomicBool::new(false),
            sends_at: std::sync::atomic::AtomicU64::new(0),
            copy_queue,
            copy_fence,
            copy_sent: std::sync::atomic::AtomicU64::new(0),
            copy_waited: Mutex::new([0; 2]),
            tiles_fence,
            tiles_sent: std::sync::atomic::AtomicU64::new(0),
            tiles_waited: std::sync::atomic::AtomicU64::new(0),
            event,
            rtv_size,
            dsv_size,
            messages,
            presenter: Mutex::new(None),
            adapter,
            shadow_od,
        })
    }
}

/// What the host device must have for the layer's barriers: D3D12 enhanced
/// barriers (`D3D12_OPTIONS12.EnhancedBarriersSupported`), and its lists as
/// `ID3D12GraphicsCommandList7`, whose `Barrier` records them. The title's
/// barrier groups and the layer's own waits go to the host as enhanced
/// barriers (`crate::barriers`), and a title texture's host texture is
/// made in the layout the title names, which `ID3D12Device10` takes. The
/// error names the missing one; a device without it is no host device.
fn enhanced_barriers(device: &ID3D12Device) -> Result<(), DeviceFailure> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: writes `options` of the given size.
    let query = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut options).cast(), size_of_val(&options) as u32)
    };
    check_barrier_support(query.map(|_| options.EnhancedBarriersSupported.as_bool()))?;
    device.cast::<ID3D12Device10>().map_err(|e| {
        windows::core::Error::new(
            e.code(),
            "the host device is no ID3D12Device10 (D3D12 enhanced barriers: a texture made in a layout), which the \
             layer requires",
        )
    })?;
    crate::allocators::closed_list(crate::allocators::DIRECT, device)?
        .cast::<ID3D12GraphicsCommandList7>()
        .map(drop)
        .map_err(|e| {
            windows::core::Error::new(
                e.code(),
                "the host device's command lists are no ID3D12GraphicsCommandList7 (D3D12 enhanced barriers), \
                 which the layer requires",
            )
        })?;
    Ok(())
}

fn check_barrier_support(query: windows::core::Result<bool>) -> Result<(), DeviceFailure> {
    if query.inspect_err(|error| tracing::warn!(%error, "host device: enhanced barriers query failed"))? {
        return Ok(());
    }
    Err(DeviceFailure {
        error: windows::core::Error::new(
            DXGI_ERROR_UNSUPPORTED,
            "the host device has no D3D12 enhanced barriers (D3D12_OPTIONS12.EnhancedBarriersSupported), which \
             the layer requires",
        ),
        missing_barriers: true,
    })
}

/// Two held copies per set, so alternating colliding views stay lock-free.
const HELD_LATELY_SETS: usize = 64;
type HeldLately = [HeldSet; HELD_LATELY_SETS];

#[derive(Default)]
struct HeldSet([std::sync::atomic::AtomicUsize; 2]);

impl HeldSet {
    #[inline(always)]
    fn contains(&self, copy: usize) -> bool {
        self.0[0].load(Ordering::Relaxed) == copy || self.0[1].load(Ordering::Relaxed) == copy
    }

    /// Called under the deferred lock, after the map holds the copy.
    #[inline]
    fn remember(&self, copy: usize) {
        let [first, second] = &self.0;
        let old = first.load(Ordering::Relaxed);
        if old != 0 {
            if second.load(Ordering::Relaxed) == 0 {
                second.store(copy, Ordering::Relaxed);
                return;
            }
            second.store(old, Ordering::Relaxed);
        }
        first.store(copy, Ordering::Relaxed);
    }
}

/// Places of a list's `used_lately` texture-use fast cache.
const USED_LATELY: usize = 32;

#[inline(always)]
fn held_lately_set(copy: usize) -> usize {
    ((copy as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize
}

#[inline(always)]
fn used_lately_slot(copy: usize) -> usize {
    ((copy as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 59) as usize
}

/// Dirty-field bitmask on [`HostList`] so [`HostList::clear`], submission
/// helpers, and read-only scans skip locking untouched mutex-protected fields.
const DIRTY_SYNCED_TWIN: u16 = 1 << 0;
const DIRTY_BARRIER_BATCHES: u16 = 1 << 1;
const DIRTY_NAMED: u16 = 1 << 2;
const DIRTY_ENTRIES: u16 = 1 << 3;
const DIRTY_AWAY: u16 = 1 << 4;
const DIRTY_TWINS: u16 = 1 << 5;
const DIRTY_PIPELINES: u16 = 1 << 6;
const DIRTY_CARD_READS: u16 = 1 << 7;
const DIRTY_CARD_CONSTANTS: u16 = 1 << 8;
const DIRTY_NOTES: u16 = 1 << 9;
const DIRTY_SCRATCH: u16 = 1 << 10;
const DIRTY_CARD_FILLS: u16 = 1 << 11;
const DIRTY_CARD_DECLARED: u16 = 1 << 12;
const DIRTY_CARD_CLOSED: u16 = 1 << 13;
const DIRTY_GPU_WRITES: u16 = 1 << 14;

/// A mask can add a second field to one already marked by this recording.
/// Only skip the atomic update when *all* the requested fields are dirty.
#[inline(always)]
fn mark_fields(dirty: &std::sync::atomic::AtomicU16, bits: u16) {
    if dirty.load(Ordering::Relaxed) & bits != bits {
        dirty.fetch_or(bits, Ordering::Relaxed);
    }
}

/// A host command list, recorded from allocators of the threads that open
/// it (`crate::allocators`).
pub(crate) struct HostList {
    pub(crate) list: ID3D12GraphicsCommandList,
    /// The same list as `ID3D12GraphicsCommandList7`, for its `Barrier`
    /// (`crate::barriers`): cast once when the list is made.
    pub(crate) list7: ID3D12GraphicsCommandList7,
    /// True when this host list is backed by a `D3D12_COMMAND_LIST_TYPE_COMPUTE`
    /// allocator (`LARP_ASYNC_COMPUTE=1`).
    pub(crate) compute: bool,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Copies the list holds (`Deferred::copies_held`), each at the place
    /// its address falls on, 0 for none: [`HostList::hold_copy`] of one of
    /// them returns with no lock. Written with `deferred` locked, and
    /// emptied with it ([`HostList::clear`]), so a copy found here is held.
    held_lately: HeldLately,
    /// Direct-mapped recent `(copy_ptr, wanted)` cache for [`HostList::uses`]
    /// so repeat draws hitting the same MRTs/depth/SRV textures skip locking
    /// `self.named` and hashing into `FastMap`.
    used_lately_copy: [std::sync::atomic::AtomicUsize; USED_LATELY],
    used_lately_wanted: [std::sync::atomic::AtomicU32; USED_LATELY],
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// The title textures the list names, by host copy: by a use of a
    /// command of the title's ([`HostList::uses`]) or by a barrier of the
    /// title's ([`HostList::stated`]). The list moves none of them itself
    /// (`crate::barriers`): what it reads and writes is for the order
    /// between the host queues ([`Touch`]). Holding the copies keeps every
    /// texture the list names alive until it is reset, even if the title
    /// releases the resource first.
    named: Mutex<FastMap<usize, Named>>,
    /// The layouts the list's title barriers leave their textures in, in
    /// recorded order: host copy, subresource range, host layout. Applied
    /// to the textures when the list is submitted
    /// ([`HostList::layouts_submitted`]).
    entries: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, [u32; 6], u32)>>,
    /// The textures of the layer's own that the list has out of their
    /// resting state now, each with the state it is in
    /// ([`HostList::own_use`]): back there before the list closes.
    away: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)>>,
    /// The twins of depth textures the list's commands name
    /// ([`HostList::holds_twin`]), by twin.
    twins: Mutex<FastMap<usize, std::sync::Arc<crate::resource::Twin>>>,
    /// The pass that draws a depth plane's twin into the plane was
    /// recorded and left the list with its own heap, graphics root
    /// signature, pipeline, target, viewport, scissor and topology
    /// ([`HostList::pass_state_left`]).
    pass_state: std::sync::atomic::AtomicBool,
    /// How often the last use of a texture the list names changed
    /// ([`HostList::uses_key`]), and how often to one that writes it
    /// ([`HostList::texture_writes`]).
    uses_changed: std::sync::atomic::AtomicU64,
    texture_writes: std::sync::atomic::AtomicU64,
    /// For `crate::copyback`: the list that runs behind the submission
    /// this list ends, copying the textures read through readback buffers
    /// that it wrote, made when it is first needed.
    behind: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// The leases of the allocators the list and its list behind last
    /// recorded from, held until that recording is done with: the list
    /// is opened again, given back ([`HostList::release`]) or dropped. The
    /// list's is `None` once given back: it holds nothing to run then.
    leases: Mutex<[Option<crate::allocators::Lease>; 2]>,
    /// The pipelines the list binds, for reports of slow submissions.
    /// Stored as `Vec<Arc<str>>` (deduplicated lazily on slow/crash logs) to
    /// avoid `BTreeSet<String>` balancing and heap allocation on pipeline switches.
    pipelines: Mutex<Vec<std::sync::Arc<str>>>,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` only for diagnostics.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Device-local slab(s) for card-side constant/padded SRV copies (`HostList::card_constants`),
    /// taken from the global [`CARD_CONST_SPARE`] pool on first use and returned on
    /// `HostList::reset()` / `Drop` so idle command lists pin zero `Pool::Bind` VRAM.
    card_constants: Mutex<CardConstants>,
    /// What those copies read: the host copy (its pointer) and the title
    /// addresses (from, to), for the order between the host queues
    /// ([`Touch`]).
    card_reads: Mutex<Vec<(usize, usize, usize)>>,
    /// Whether this list recorded ray-tracing traversal reads (`rt::structure`
    /// or `rt::heap_structures`) or acceleration-structure/positions writes
    /// (`rt::record_jobs` or `rt::copied`), for cross-queue ordering in [`Touch`]
    /// (larp #5507).
    rt_read: std::sync::atomic::AtomicBool,
    rt_write: std::sync::atomic::AtomicBool,
    /// What the title's list holds that this host list does not show, as
    /// [`Repeat`] bits; set when a submission takes it ([`HostList::mark`]).
    repeat: std::sync::atomic::AtomicU8,
    /// With [`fill_late`]: fills of this submission done on the card, in its
    /// prelude: the scratch chunk and the offset in it, the host copy and
    /// the offset in its buffer, the bytes.
    card_fills: Mutex<Vec<CardFill>>,
    /// With [`copy_late`]: the ranges of host copies this submission's
    /// card copies write (copy, address, bytes), declared as shaders'
    /// writes are (`Step::GpuWrite`) so that the flight's landing puts
    /// them into title memory. Set anew at each submission of the list.
    card_declared: Mutex<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>>,
    /// With [`refresh_late`]: the ranges of host copies this submission's
    /// card copies write from another copy (copy, address, bytes, the
    /// other copy), kept closed until the flight lands ([`Closed`]). Set
    /// anew at each submission of the list.
    card_closed: Mutex<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, std::sync::Arc<crate::shadow::Shadow>)>>,
    /// The list's number ([`fresh_id`]), taken anew at every reset: two
    /// equal ones are the same list with no reset between.
    id: std::sync::atomic::AtomicU64,
    /// Moved wherever `Deferred::refreshed` is emptied while the list
    /// records: with [`HostList::id`], [`HostList::refresh_key`].
    refresh_epoch: std::sync::atomic::AtomicU64,
    /// Bumped whenever a GPU command on this list may write or synchronize
    /// memory (barriers, dispatches, copies, clears, foreign passes); scopes
    /// `draw::State`'s cached zero-GS indirect argument expansion.
    indirect_epoch: std::sync::atomic::AtomicU64,
    /// Whether at least one GPU-observable command (draw, dispatch, indirect,
    /// barrier, copy, clear, resolve, occlusion query, or foreign pass) was
    /// recorded since the list opened. Empty / state-only lists are skipped
    /// at `ExecuteCommandLists` (`Host::submit`).
    gpu_work: std::sync::atomic::AtomicU8,
    /// What depth/twin copies made equal on this list when `gpu_work` is
    /// GPU_TWIN_SYNCED (tracks up to 8 concurrent pairs under `LARP_TWIN_VERSIONING`).
    synced_twin: Mutex<TwinSyncTracker>,
    /// Title barriers can be replayed on a submission prelude when the
    /// list only records barriers and no depth-twin work or other commands.
    barrier_batches: Mutex<Vec<crate::barriers::Batch>>,
    /// Coalesced in-list enhanced barriers queued until the next GPU action
    /// or list close (`HostList::queue_barriers` / `flush_pending_barriers`).
    has_pending_barriers: std::sync::atomic::AtomicBool,
    pending_barriers: Mutex<crate::barriers::Batch>,
    /// A logically closed title recording whose worker left the native list
    /// open. Only the submitter can append commands after that handoff.
    pending_close: std::sync::atomic::AtomicBool,
    /// Bitmask of optional mutex-protected fields touched since the last clear
    /// (`DIRTY_*`), so `clear()` and submission scans skip untouched mutexes.
    dirty: std::sync::atomic::AtomicU16,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The title's occlusion queries recorded into it (`crate::query`).
    queries: crate::query::OnList,
    /// Its timestamps of the card's clock, for the profiler's zones
    /// (`crate::cardzones`).
    pub(crate) zones: crate::cardzones::OnList,
    /// The texts of the markers `note_op` and `note_program` set, in order
    /// (for device-removed data without marker texts), with the host GPU
    /// range a copy reads.
    notes: Mutex<Vec<Note>>,
    /// With `LARP_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// What `crate::barriers` keeps of the list's draws and barrier calls
    /// (`crate::barriers::Marks`).
    #[cfg(feature = "diagnostics")]
    barrier_marks: Mutex<crate::barriers::Marks>,
}

/// An allocator and a closed list of their own (the card copies' lists,
/// [`Host::own_pair`]).
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// The recording at the end of a submission's final fence group.
pub(crate) enum SubmissionTail<'a> {
    Title(&'a HostList),
    CopyBack(&'a HostList, &'a ID3D12GraphicsCommandList),
    Prelude(bool, Small),
}

impl SubmissionTail<'_> {
    pub(crate) fn list(&self) -> &ID3D12GraphicsCommandList {
        match self {
            Self::Title(title) => &title.list,
            Self::CopyBack(_, list) => list,
            Self::Prelude(_, (_, list)) => list,
        }
    }

    pub(crate) fn mark(&self, name: &'static str) {
        match self {
            Self::Title(title) => crate::cardzones::own(title, name),
            Self::CopyBack(..) | Self::Prelude(..) => crate::cardzones::layer(self.list(), false, name),
        }
    }

    pub(crate) fn finish_mark(&self) {
        if !matches!(self, Self::Title(_)) {
            crate::cardzones::layer_close(self.list());
        }
    }

    pub(crate) fn close(self, number: u64, lists: &mut Vec<Option<ID3D12CommandList>>) {
        match self {
            Self::Title(title) => title.finish_pending_close(),
            Self::CopyBack(owner, list) => {
                owner.close_behind(list);
                lists.push(Some((*list).clone().into()));
            }
            Self::Prelude(compute, small) => {
                // SAFETY: this thread owns the open list and its allocator lease.
                let closed = unsafe { small.1.Close() }.and_then(|()| small.1.cast());
                match closed {
                    Ok(list) => lists.push(Some(list)),
                    Err(e) => fail(format_args!("the submission prelude did not close ({e})")),
                }
                keep_small_for(compute, number, small, Vec::new());
            }
        }
    }
}

/// The places in [`HostList::leases`].
const LEASE_LIST: usize = 0;
const LEASE_BEHIND: usize = 1;

const GPU_EMPTY: u8 = 0;
const GPU_BARRIERS: u8 = 1;
const GPU_COMMANDS: u8 = 2;
const GPU_TWIN_SYNCED: u8 = 3;

/// An open native list holds its allocator exclusively. Limit the number
/// parked by title workers while waiting for a submission to take them.
const MOST_PENDING_CLOSES: usize = 64;
static PENDING_CLOSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn defer_close() -> bool {
    static DEFER: OnceLock<bool> = OnceLock::new();
    *DEFER.get_or_init(|| {
        !std::env::var("LARP_DEFER_CLOSE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
    })
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
pub(crate) const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads.
type Note = (String, Option<(u64, u64)>);

/// What a title list submitted holds beside its host list
/// (`crate::list`'s `taking`).
#[derive(Clone, Copy, Default)]
pub(crate) struct Repeat {
    /// The title recorded a wait for earlier work (pipeline sync 0x420)
    /// into it: the title's setup lists, run before a list that reuses a
    /// transient page another queue, or this one earlier in the frame,
    /// released. Its submission goes behind everything submitted before it
    /// on both host queues.
    pub(crate) syncs: bool,
    /// It is submitted again with no reset since its last submission: its
    /// host list is one given back, which is not run, and the wait is
    /// recorded anew.
    pub(crate) again: bool,
    /// And its first submission did work besides its syncs, which is not
    /// run again.
    pub(crate) worked: bool,
}

/// What a list does with a title texture ([`HostList::named`]).
struct Named {
    /// Held until the list is reset.
    _copy: std::sync::Arc<crate::resource::HostTexture>,
    /// The list's last use of it ([`HostList::uses`]): the legacy state
    /// of a use that writes it, [`TEXTURE_READ`] for any that reads it, 0
    /// with none yet; and the states of the uses since that last changed,
    /// together.
    last: u32,
    seen: u32,
    /// A command of the list writes it, or a barrier of the title's in the
    /// list takes it to a layout the title writes it in.
    write: bool,
}

impl Named {
    fn of(copy: &std::sync::Arc<crate::resource::HostTexture>) -> Named {
        Named { _copy: copy.clone(), last: 0, seen: 0, write: false }
    }
}

/// The host states in which a texture is written (target, unordered
/// access, depth write, stream out, copy and resolve destination, video
/// writes, ray-tracing structure): a list whose uses of a texture have
/// none of them only reads it.
const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2_0000 | 0x8_0000 | 0x40_0000 | 0x80_0000;

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
pub(crate) const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
pub(crate) const PLANE_STEPS: &str = r#"
Texture2DArray<uint> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
pub(crate) const PLANE_FLOATS: &str = r#"
Texture2DArray<float> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with a pass for
/// each command that writes a twin of a depth plane (a handful a frame)
/// the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("larp"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("shaders of ours: one did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "depth planes: no pipeline to draw one from its twin; such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: `range` lives through serialization inside
        // `root_signature_from_params`; the PSO points at live data.
        unsafe {
            let range = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let param = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let root = root_signature_from_params(device, &[param])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: the list records
/// nothing of the title's after it, or has the title's state set again
/// (`HostList::pass_state_left`).
fn record_plane_pass(
    range: [u32; 6],
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    let slice_count = u32::from(of.DepthOrArraySize);
    let mip_count = u32::from(of.MipLevels);
    if slice_count == 0 || mip_count == 0 {
        return;
    }
    // Hoist invariant heap/root/pipeline/topology setup outside the slice*mip loop.
    // SAFETY: an open list and live pass objects (alive for the process).
    unsafe {
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
        );
    }
    let mut last_dims: (u32, u32) = (0, 0);
    for slice in range[2]..range[2] + range[3] {
        for mip in range[0]..range[0] + range[1] {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                crate::shows::wrote(cpu, Some(plane), "as a pass's view of a plane");
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                if (width, height) != last_dims {
                    list.RSSetViewports(&[D3D12_VIEWPORT {
                        TopLeftX: 0.0,
                        TopLeftY: 0.0,
                        Width: width as f32,
                        Height: height as f32,
                        MinDepth: 0.0,
                        MaxDepth: 1.0,
                    }]);
                    list.RSSetScissorRects(&[RECT {
                        left: 0,
                        top: 0,
                        right: width as i32,
                        bottom: height as i32,
                    }]);
                    last_dims = (width, height);
                }
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of the subresources `sub` (a barrier's
/// range) of depth texture `depth` into its colour twin (`colour`) or of
/// the twin's into the depth texture, each side where a copy may read or
/// write it: textures of one size in one format family, which the host
/// copies as they are; or, for the twin of a stencil plane, that plane
/// alone and whole, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &crate::resource::HostTexture,
    twin: &crate::resource::Twin,
    sub: [u32; 6],
    colour: bool,
) -> bool {
    let whole = sub == crate::barriers::WHOLE;
    let [mips, slices, _] = depth.shape();
    let depth = &depth.texture;
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures of one shape.
        unsafe {
            if whole {
                list.CopyResource(to, from);
            } else if sub[1] == 0 {
                list.CopyTextureRegion(&subresource(to, sub[0]), 0, 0, 0, &subresource(from, sub[0]), None);
            } else {
                for slice in sub[2]..(sub[2] + sub[3]).min(slices) {
                    for mip in sub[0]..(sub[0] + sub[1]).min(mips) {
                        let index = mip + slice * mips;
                        list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &subresource(from, index), None);
                    }
                }
            }
        }
        return true;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return false };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut stack_rows = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 16];
    let mut heap_rows = Vec::new();
    let rows: &mut [D3D12_PLACED_SUBRESOURCE_FOOTPRINT] = if (planes as usize) <= stack_rows.len() {
        &mut stack_rows[..planes as usize]
    } else {
        heap_rows.resize(planes as usize, D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default());
        &mut heap_rows
    };
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let Some(range) = plane_range(sub, [mips, slices, 2]) else { return false };
    let selected = |i: usize| {
        let mip = i as u32 % mips;
        let slice = i as u32 / mips;
        (range[0]..range[0] + range[1]).contains(&mip)
            && (range[2]..range[2] + range[3]).contains(&slice)
    };
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            if selected(i) {
                let index = first_from + i as u32;
                list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
            }
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            if selected(i) {
                let index = first_to + i as u32;
                list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
            }
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
    true
}

/// Whether device-removed data is on (`LARP_D3D12_DRED`, in every
/// build): the runtime keeps each list's commands by kind and how far the
/// card came in it, and names what a faulting address lies in. A diagnostics
/// build notes every command for it ([`HostList::note_op`]); a build
/// without, the program of each of the title's draws and dispatches
/// ([`HostList::note_program`]), so the report of either names the programs
/// the card stood in.
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_D3D12_DRED")
            .is_some_and(|v| !v.to_string_lossy().trim().eq_ignore_ascii_case("hw"))
    })
}

/// Hardware DRED (auto-breadcrumbs + page-fault allocation data + resource
/// names) without disabling `fold_barriers` / `can_park` or emitting markers:
/// enabled by either `LARP_D3D12_DRED=1` or `LARP_D3D12_DRED=hw`.
pub(crate) fn dred_hw_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_D3D12_DRED").is_some())
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The indirect budget the lists spent since the last frame line (a run
/// late, as [`MESH_GROUPS`]): the most one list's run spent, and the runs
/// that spent all of it (their later records ran empty).
static BUDGET_SPENT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Budget words 3 and 4, a run late. Largest 1D FinalGather request and
/// number beyond the split capacity, before clamping or budget exhaustion.
#[cfg(feature = "diagnostics")]
static GATHER_ASKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the clamp noted about the records it bounded (budget words 5 and
/// 6, taken as [`MESH_GROUPS`] is): those whose counts it changed, and
/// all.
static CLAMP_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`LARP_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `LARP_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_GPU_TIMING").is_some())
}

/// [`timing`] for the other modules.
#[cfg(feature = "diagnostics")]
pub(crate) fn timing_run() -> bool {
    timing()
}

/// The heap a host resource was made in, as the device says
/// (diagnostics): its type, and for a custom heap its memory pool (L0 the
/// PC's memory, L1 the card's) and CPU page property.
#[cfg(feature = "diagnostics")]
pub(crate) fn heap_kind(resource: &ID3D12Resource) -> String {
    let mut heap = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: a plain query of a live resource.
    if unsafe { resource.GetHeapProperties(Some(&mut heap), None) }.is_err() {
        return "heap unknown (reserved?)".into();
    }
    match heap.Type.0 {
        1 => "default".into(),
        2 => "upload (PC memory)".into(),
        3 => "readback (PC memory)".into(),
        5 => "gpu-upload (card memory)".into(),
        4 => format!(
            "custom {} cpu-page {}",
            match heap.MemoryPoolPreference.0 {
                1 => "L0 (PC memory)",
                2 => "L1 (card memory)",
                _ => "pool unknown",
            },
            match heap.CPUPageProperty.0 {
                1 => "not-available",
                2 => "write-combine",
                3 => "write-back",
                _ => "unknown",
            }
        ),
        t => format!("type {t}"),
    }
}

/// Whether host objects are named: with device-removed data on, whose
/// report names the allocations a page fault hit; with NVIDIA's Aftermath
/// on (`crate::aftermath`, a build with the `aftermath` feature), whose dump names the resource a faulting
/// address lay in, alive or destroyed; or with `LARP_NAME_OBJECTS` set
/// (in every build), for a report taken outside the program: the same dump
/// through Nsight's crash-dump monitor (under vkd3d-proton the names reach
/// the driver only with `debug_utils` in `VKD3D_CONFIG`).
/// `crate::aftermath::wanted`, in a build with the `aftermath` feature.
fn aftermath_wanted() -> bool {
    #[cfg(feature = "aftermath")]
    return crate::aftermath::wanted();
    #[cfg(not(feature = "aftermath"))]
    false
}

pub(crate) fn names_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        dred_hw_on() || aftermath_wanted() || std::env::var_os("LARP_NAME_OBJECTS").is_some()
    })
}

/// Names a host object for such a report ([`names_on`]).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if names_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping and its host GPU address.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    /// In a GPU upload heap ([`SCRATCH_ON_CARD`]): the card may copy into it
    /// ([`fill_late`]); an upload heap's buffer may only be read.
    card: bool,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(&mut self.chunks);
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk: most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them (capped at 64 MiB
/// so idle `Pool::Bind` scratch never bloats VRAM).
const SPARE_MOST: u64 = 64 << 20;

/// Initial slab size for `HostList::card_constants` (`256 KiB`), avoiding a
/// permanent 1 MiB per-list allocation for lists with a few constant copies.
const CARD_CONST_FIRST: u64 = 256 << 10;
/// Overflow slab size for `HostList::card_constants` (`1 MiB`).
const CARD_CONST_FULL: u64 = 1 << 20;
/// Global spare VRAM cap for pooled `card_constants` slabs (`32 MiB`).
/// Excess slabs returned on `HostList::reset()` / `Drop` are released outside
/// the pool lock instead of hoarded.
const CARD_CONST_SPARE_MOST: u64 = 32 << 20;

/// Global spare pool for `card_constants` device-local `Pool::Bind` slabs,
/// mirroring [`Spare`] with a tight [`CARD_CONST_SPARE_MOST`] VRAM cap.
struct CardConstPool<T> {
    first: Vec<T>,
    full: Vec<T>,
    bytes: u64,
}

impl<T> CardConstPool<T> {
    fn new() -> Self {
        Self {
            first: Vec::with_capacity((CARD_CONST_SPARE_MOST / CARD_CONST_FIRST) as usize),
            full: Vec::with_capacity((CARD_CONST_SPARE_MOST / CARD_CONST_FULL) as usize),
            bytes: 0,
        }
    }

    fn take(&mut self, size: u64) -> Option<T> {
        let slab = match size {
            CARD_CONST_FIRST => self.first.pop()?,
            CARD_CONST_FULL => self.full.pop()?,
            _ => return None,
        };
        self.bytes -= size;
        Some(slab)
    }

    /// Admits returned slabs up to [`CARD_CONST_SPARE_MOST`]. Excess slabs
    /// remain in `slabs` so the caller drops their COM resources outside the lock.
    fn give(&mut self, slabs: &mut Vec<(T, u64)>) {
        let kept = slabs.extract_if(.., |&mut (_, size)| {
            if !matches!(size, CARD_CONST_FIRST | CARD_CONST_FULL)
                || size > CARD_CONST_SPARE_MOST - self.bytes
            {
                return false;
            }
            self.bytes += size;
            true
        });
        for (slab, size) in kept {
            if size == CARD_CONST_FIRST {
                self.first.push(slab);
            } else {
                self.full.push(slab);
            }
        }
    }
}

static CARD_CONST_SPARE: std::sync::LazyLock<Mutex<CardConstPool<ID3D12Resource>>> =
    std::sync::LazyLock::new(|| Mutex::new(CardConstPool::new()));

fn take_card_const_slab(host: &Host, size: u64) -> Option<ID3D12Resource> {
    if let Some(slab) = CARD_CONST_SPARE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take(size)
    {
        return Some(slab);
    }
    let buffer = host.uav_buffer(Pool::Bind, size)?;
    name(&buffer, || "list constants on the card".into());
    Some(buffer)
}

/// Detach active slabs before taking the global pool lock or releasing COM
/// references. This is also used by lists dropped without a final reset.
fn return_card_constants(constants: &Mutex<CardConstants>) {
    let mut slabs = {
        let mut active = constants.lock().unwrap_or_else(|e| e.into_inner());
        active.used = 0;
        active.readable = false;
        std::mem::take(&mut active.slabs)
    };
    if !slabs.is_empty() {
        CARD_CONST_SPARE.lock().unwrap_or_else(|e| e.into_inner()).give(&mut slabs);
    }
    // Excess buffers drop here, outside both locks.
}

/// Per-list active `card_constants` slabs. Returns all slabs to
/// [`CARD_CONST_SPARE`] on `reset()` and `Drop` (zero pinned VRAM on idle lists).
#[derive(Default)]
struct CardConstants {
    slabs: Vec<(ID3D12Resource, u64)>,
    used: u64,
    readable: bool,
}

impl CardConstants {
    fn alloc(&mut self, host: &Host, room: u64) -> Option<(&ID3D12Resource, u64, bool)> {
        if let Some((_, cap)) = self.slabs.last()
            && self.used + room <= *cap
        {
            let at = self.used;
            self.used += room;
            let was_readable = self.readable;
            return Some((&self.slabs.last()?.0, at, was_readable));
        }
        let size = if self.slabs.is_empty() && room <= CARD_CONST_FIRST {
            CARD_CONST_FIRST
        } else if room <= CARD_CONST_FULL {
            CARD_CONST_FULL
        } else {
            return None;
        };
        let slab = take_card_const_slab(host, size)?;
        self.slabs.push((slab, size));
        self.used = room;
        self.readable = false;
        Some((&self.slabs.last()?.0, 0, false))
    }
}

/// A shared 64 KiB zero-filled upload buffer used by `HostList::card_srv_padded`
/// to zero-pad truncated promoted constant-offset root SRVs without touching
/// `shadow.rs`.
fn zeros_copy_source(host: &Host) -> Option<&'static ID3D12Resource> {
    static ZEROS: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
    ZEROS
        .get_or_init(|| {
            const LEN: u64 = 0x1_0000;
            let (buffer, data) = host.upload_buffer(Pool::Bind, LEN)?;
            name(&buffer, || "promoted root SRV zero-pad source".into());
            // SAFETY: upload buffer mapped for `LEN` bytes, zero-initialized once.
            unsafe { std::ptr::write_bytes(data, 0, LEN as usize) };
            Some(buffer)
        })
        .as_ref()
}

// Lists share their scratch chunks: a list takes a chunk when it first
// needs one, a small one first, and gives all of them back when it is
// reset or dropped, for the next list ([`SPARE`]). A list that kept every
// chunk it ever took (4 MiB each) for as long as it lived, used or not,
// and the host lists of held submissions, which live for one submission,
// each making theirs anew: some 57 upload buffers of 4 MiB made, zeroed
// and freed per frame of gameplay.

/// The lists' scratch memory (what draws read of constant buffer views
/// filled at submission, root views not on a 256-byte line, made
/// rectangles, replay tables) is in the card's memory, mapped for the CPU
/// to write, where the host has such heaps.
///
/// Upload memory is where vkd3d-proton chooses: in the card's memory
/// through the large BAR, within a budget of a sixteenth of the card, as
/// long as nothing was ever made in a GPU upload heap; from the first such
/// buffer on (the walks' page directory, `crate::memory`, or windows with
/// [`crate::shadow`]'s mapped windows) every upload buffer made is in the
/// PC's memory ("UPLOAD_HEAP memory will not use ReBar memory because the
/// game has allocated memory from the GPU_UPLOAD_HEAP in the past",
/// `libs/vkd3d/memory.c`), and every draw's constants are read over the
/// bus. A buffer asked for in a GPU upload heap is in the card's memory
/// whatever was made before. The CPU only writes scratch memory (fills at
/// submission, tables when recording); nothing reads it back.
///
/// Scratch chunks made in the card's memory, and their bytes.
pub(crate) static SCRATCH_ON_CARD: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A buffer of `size` bytes for scratch memory: in the card's memory
/// ([`SCRATCH_ON_CARD`]) if the host can, else upload memory.
#[track_caller]
fn scratch_buffer(host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if let Some(made) = host.card_mapped_buffer(Pool::Bind, size) {
        crate::made::at("card-mapped buffer", size);
        SCRATCH_ON_CARD[0].fetch_add(1, Ordering::Relaxed);
        SCRATCH_ON_CARD[1].fetch_add(size, Ordering::Relaxed);
        return Some(made);
    }
    host.upload_buffer(Pool::Bind, size)
}

/// The two sizes handed out by HostList::scratch_at share one byte limit.
/// Keep the most recently returned chunk of each size at the end of its stack.
struct Spare<T> {
    first: Vec<T>,
    full: Vec<T>,
    bytes: u64,
}

impl<T> Spare<T> {
    fn new() -> Self {
        // Reserve just the slots, before taking the pool lock. Even when all
        // 128 MiB is one size, returning a chunk never has to grow a stack.
        Spare {
            first: Vec::with_capacity((SPARE_MOST / SCRATCH_FIRST) as usize),
            full: Vec::with_capacity((SPARE_MOST / SCRATCH_CHUNK) as usize),
            bytes: 0,
        }
    }

    fn take(&mut self, size: u64) -> Option<T> {
        let chunk = match size {
            SCRATCH_FIRST => self.first.pop()?,
            SCRATCH_CHUNK => self.full.pop()?,
            _ => return None,
        };
        self.bytes -= size;
        Some(chunk)
    }

    /// Admit chunks in return order. Leave the rest in the caller's vector
    /// so their resources can be freed after unlocking the pool.
    fn give(&mut self, chunks: &mut Vec<(T, u64)>) {
        let kept = chunks.extract_if(.., |&mut (_, size)| {
            if !matches!(size, SCRATCH_FIRST | SCRATCH_CHUNK) || size > SPARE_MOST - self.bytes {
                return false;
            }
            self.bytes += size;
            true
        });
        for (chunk, size) in kept {
            if size == SCRATCH_FIRST {
                self.first.push(chunk);
            } else {
                self.full.push(chunk);
            }
        }
    }
}

/// Scratch chunks no list holds.
static SPARE: std::sync::LazyLock<Mutex<Spare<Chunk>>> =
    std::sync::LazyLock::new(|| Mutex::new(Spare::new()));

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data) = scratch_buffer(host, size)?;
    name(&buffer, || "list scratch".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    // SAFETY: as above; a plain query.
    let card = unsafe {
        let mut heap = D3D12_HEAP_PROPERTIES::default();
        buffer.GetHeapProperties(Some(&mut heap), None).is_ok() && heap.Type.0 == 5 // GPU_UPLOAD
    };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
        gpu,
        card,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: &mut Vec<(Chunk, u64)>) {
    if !chunks.is_empty() {
        give_chunks_to(chunks, &SPARE, &ALIVE);
    }
}

fn give_chunks_to<T>(chunks: &mut Vec<(T, u64)>, pool: &Mutex<Spare<T>>, alive: &[AtomicU64; 8]) {
    {
        let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
        let (count, bytes) = (chunks.len(), spare.bytes);
        spare.give(chunks);
        if chunks.len() != count {
            alive[3].fetch_add((count - chunks.len()) as u64, Ordering::Relaxed);
            alive[4].fetch_add(spare.bytes - bytes, Ordering::Relaxed);
        }
    }
    if !chunks.is_empty() {
        alive[1].fetch_sub(chunks.len() as u64, Ordering::Relaxed);
        // Match the atomic counter's wrapping arithmetic even for rejected sizes.
        let released = chunks.iter().fold(0u64, |sum, c| sum.wrapping_add(c.1));
        alive[2].fetch_sub(released, Ordering::Relaxed);
    }
    // Drop rejected resources outside the pool lock. Keep at most four
    // empty slots per list (160 bytes on x64) for the next recording.
    if chunks.capacity() > 4 {
        *chunks = Vec::new();
    } else {
        chunks.clear();
    }
}

#[cfg(test)]
mod scratch_pool_tests {
    use super::*;

    #[test]
    fn takes_the_last_returned_chunk_of_the_requested_size() {
        let mut pool = Spare::new();
        let mut chunks = vec![(1, SCRATCH_FIRST), (2, SCRATCH_CHUNK)];
        pool.give(&mut chunks);
        assert!(chunks.is_empty());
        chunks.extend([(3, SCRATCH_FIRST), (4, SCRATCH_CHUNK)]);
        pool.give(&mut chunks);
        assert!(chunks.is_empty());
        assert_eq!(pool.take(SCRATCH_FIRST), Some(3));
        assert_eq!(pool.take(SCRATCH_FIRST), Some(1));
        assert_eq!(pool.take(SCRATCH_FIRST), None);
        assert_eq!(pool.bytes, 2 * SCRATCH_CHUNK);
        assert_eq!(pool.take(SCRATCH_CHUNK), Some(4));
        assert_eq!(pool.take(SCRATCH_CHUNK), Some(2));
        assert_eq!(pool.bytes, 0);
    }

    #[test]
    fn both_sizes_share_the_limit_and_a_smaller_chunk_can_still_fit() {
        let mut pool = Spare::new();
        let count = ((SPARE_MOST - SCRATCH_FIRST) / SCRATCH_FIRST) as usize;
        pool.give(&mut vec![(0, SCRATCH_FIRST); count]);
        let mut chunks = vec![(1, SCRATCH_CHUNK), (2, SCRATCH_FIRST), (3, SCRATCH_FIRST)];
        pool.give(&mut chunks);
        assert_eq!(chunks, [(1, SCRATCH_CHUNK), (3, SCRATCH_FIRST)]);
        assert_eq!(pool.bytes, SPARE_MOST);
        assert_eq!(pool.take(SCRATCH_CHUNK), None);
        assert_eq!(pool.take(SCRATCH_FIRST), Some(2));
        assert_eq!(pool.bytes, SPARE_MOST - SCRATCH_FIRST);
    }

    #[test]
    fn unsupported_sizes_never_enter_the_pool_or_overflow_return_accounting() {
        let pool = Mutex::new(Spare::new());
        let alive = [const { AtomicU64::new(0) }; 8];
        let mut chunks = vec![(0, u64::MAX), (1, 1), (2, SCRATCH_FIRST)];
        for &(_, bytes) in &chunks {
            alive[1].fetch_add(1, Ordering::Relaxed);
            alive[2].fetch_add(bytes, Ordering::Relaxed);
        }
        give_chunks_to(&mut chunks, &pool, &alive);
        assert!(chunks.is_empty());
        assert_eq!(alive[1].load(Ordering::Relaxed), 1);
        assert_eq!(alive[2].load(Ordering::Relaxed), SCRATCH_FIRST);
        let mut spare = pool.lock().unwrap();
        assert_eq!(spare.bytes, SCRATCH_FIRST);
        assert_eq!(spare.take(SCRATCH_FIRST), Some(2));
        assert_eq!(spare.bytes, 0);
    }

    #[test]
    fn successive_resets_reuse_slots_and_count_only_admitted_chunks() {
        let pool = Mutex::new(Spare::new());
        let alive = [const { AtomicU64::new(0) }; 8];
        let full = SPARE_MOST / SCRATCH_CHUNK;
        let mut chunks = Vec::with_capacity(4);
        let slots = chunks.as_ptr();
        alive[1].store(full + 2, Ordering::Relaxed);
        alive[2].store(SPARE_MOST + 2 * SCRATCH_FIRST, Ordering::Relaxed);
        for n in 0..full - 1 {
            chunks.push((n, SCRATCH_CHUNK));
            give_chunks_to(&mut chunks, &pool, &alive);
            assert!(chunks.is_empty());
            assert_eq!(chunks.as_ptr(), slots);
        }
        // A small return rules out the next full chunk, but leaves space for another small one.
        chunks.extend([(full, SCRATCH_FIRST), (full + 1, SCRATCH_CHUNK), (full + 2, SCRATCH_FIRST)]);
        give_chunks_to(&mut chunks, &pool, &alive);
        assert!(chunks.is_empty());
        assert_eq!(chunks.as_ptr(), slots);
        let kept = SPARE_MOST - SCRATCH_CHUNK + 2 * SCRATCH_FIRST;
        for (i, expected) in [(1, full + 1), (2, kept), (3, full + 1), (4, kept)] {
            assert_eq!(alive[i].load(Ordering::Relaxed), expected);
        }
        let mut spare = pool.lock().unwrap();
        assert_eq!(spare.bytes, kept);
        assert_eq!(spare.take(SCRATCH_CHUNK), Some(full - 2));
        assert_eq!(spare.take(SCRATCH_FIRST), Some(full + 2));
        assert_eq!(spare.take(SCRATCH_FIRST), Some(full));
    }

    #[test]
    fn reset_reuses_small_slot_arrays_and_drops_rejections_after_unlocking() {
        use std::sync::{Arc, Weak};

        struct Probe(Weak<Mutex<Spare<Probe>>>);

        impl Drop for Probe {
            fn drop(&mut self) {
                if let Some(pool) = self.0.upgrade() {
                    assert!(pool.try_lock().is_ok());
                }
            }
        }

        let pool = Arc::new(Mutex::new(Spare::new()));
        let alive = [const { AtomicU64::new(0) }; 8];
        let full = SPARE_MOST / SCRATCH_CHUNK;
        let mut chunks: Vec<_> = (0..=full).map(|_| (Probe(Arc::downgrade(&pool)), SCRATCH_CHUNK)).collect();
        alive[1].store(full + 1, Ordering::Relaxed);
        alive[2].store(SPARE_MOST + SCRATCH_CHUNK, Ordering::Relaxed);
        let mut first = vec![chunks.pop().unwrap()];
        give_chunks_to(&mut first, &pool, &alive);
        assert!(first.is_empty());
        assert_eq!(alive[4].load(Ordering::Relaxed), SCRATCH_CHUNK);
        give_chunks_to(&mut chunks, &pool, &alive);
        assert_eq!(chunks.capacity(), 0);
        let mut small = Vec::with_capacity(4);
        small.push((Probe(Arc::downgrade(&pool)), SCRATCH_FIRST));
        alive[1].fetch_add(1, Ordering::Relaxed);
        alive[2].fetch_add(SCRATCH_FIRST, Ordering::Relaxed);
        give_chunks_to(&mut small, &pool, &alive);
        assert!(small.is_empty());
        assert_eq!(small.capacity(), 4);
        assert_eq!(Arc::weak_count(&pool), full as usize);
        for (i, expected) in [(1, full), (2, SPARE_MOST), (3, full), (4, SPARE_MOST)] {
            assert_eq!(alive[i].load(Ordering::Relaxed), expected);
        }
    }
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, set where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
    /// The fetch inside flights ([`inflight_fetch`]), if it is on and was
    /// made.
    inflight: Option<CardInflight>,
}

/// What the fetch inside flights needs ([`inflight_fetch`], [`CARD_FETCH`]).
struct CardInflight {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// PC memory, mapped (buffer, mapping, bytes): dword 0 the counter of
    /// tickets, then one dword per dword of `CardWork::differs`, the entry
    /// of that piece.
    table: (ID3D12Resource, usize, u64),
    /// PC memory, mapped (buffer, mapping, slots of [`INFLIGHT_SLOT`]
    /// bytes): where the pieces come down.
    fetched: (ID3D12Resource, usize, u32),
    /// Every ticket below it belongs to a landed flight: its slot may be
    /// written over. Raised by the thread that lands flights; read when a
    /// compare's list is recorded (an older value only gives fewer slots).
    landed: u32,
    /// What fetches the old way brought (copy, offsets, and the highest
    /// send whose lists were surely on the queue ahead of the fetch: its
    /// order of the queue less one). A flight sent at or before that ran
    /// ahead of the fetch, so the CPU's side holds those bytes as the card
    /// had them after the flight, or newer: the flight's own slot is older
    /// there and is not merged there. Dropped once every flight sent up to
    /// it has landed.
    brought: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

pub(crate) fn root_param_constants(
    shader_register: u32,
    num_32bit_values: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
                Num32BitValues: num_32bit_values,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

pub(crate) fn root_param_descriptor(
    parameter_type: D3D12_ROOT_PARAMETER_TYPE,
    shader_register: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: parameter_type,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// Serializes and creates a root signature from `params` without relying on
/// HLSL `[RootSignature(...)]`, which Wine's `vkd3d-shader` drops.
pub(crate) fn root_signature_from_params(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER],
) -> windows::core::Result<ID3D12RootSignature> {
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    // SAFETY: `desc` points at the live `params` slice and the serialized
    // blob bytes are consumed completely before `blob` is dropped.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

pub(crate) fn card_compare_root_signature(
    device: &ID3D12Device,
) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 6),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// [`CARD_FETCH`]'s root signature: 8 constants, the copy, the tickets'
/// table, the slots and the compare's results.
pub(crate) fn card_fetch_root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 8),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
        ],
    )
}

const HEAP_SCATTER_HLSL: &str = r#"
cbuffer Params : register(b0) {
    uint base_entry;
    uint entry_count;
};
ByteAddressBuffer entries : register(t0);
ByteAddressBuffer src : register(t1);
RWByteAddressBuffer dst : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex) {
    uint idx = base_entry + gid.x;
    if (idx >= entry_count) return;
    uint3 e = entries.Load3(idx * 16);
    uint src_off = e.x;
    uint dst_off = e.y;
    uint len_dw  = e.z;
    for (uint i = gtid; i < len_dw; i += 64) {
        uint off = i << 2;
        dst.Store(dst_off + off, src.Load(src_off + off));
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct ScatterEntry {
    src_off: u32,
    dst_off: u32,
    len_dw: u32,
    _pad: u32,
}

/// Maximum number of `ScatterEntry` elements addressable by the HLSL compute
/// shader's 32-bit byte offset (`idx * 16` without wrapping `u32::MAX`).
const MAX_SCATTER_ENTRIES: usize = (u32::MAX as usize) / std::mem::size_of::<ScatterEntry>();

/// Validates `[start_idx, end_idx)` against the shader's 32-bit byte-offset
/// limit and returns `(start, count)` as `u32`, or `None` to fall back to
/// `copy_send`.
fn checked_scatter_range(start_idx: usize, end_idx: usize) -> Option<(u32, u32)> {
    if end_idx < start_idx || end_idx > MAX_SCATTER_ENTRIES {
        return None;
    }
    let start = u32::try_from(start_idx).ok()?;
    let count = u32::try_from(end_idx - start_idx).ok()?;
    start.checked_add(count)?;
    Some((start, count))
}

#[cfg(test)]
mod scatter_range_tests {
    use super::{MAX_SCATTER_ENTRIES, checked_scatter_range};

    #[test]
    fn scatter_range_accepts_in_bounds_and_rejects_32bit_byte_overflow() {
        assert_eq!(checked_scatter_range(0, 0), Some((0, 0)));
        assert_eq!(checked_scatter_range(10, 74), Some((10, 64)));
        assert_eq!(
            checked_scatter_range(MAX_SCATTER_ENTRIES - 1, MAX_SCATTER_ENTRIES),
            Some(((MAX_SCATTER_ENTRIES - 1) as u32, 1))
        );
        // Past 32-bit `idx * 16` addressable limit -> must fall back to CopyBufferRegion.
        assert_eq!(checked_scatter_range(0, MAX_SCATTER_ENTRIES + 1), None);
        assert_eq!(checked_scatter_range(MAX_SCATTER_ENTRIES, MAX_SCATTER_ENTRIES + 1), None);
        // Inverted range -> rejected.
        assert_eq!(checked_scatter_range(5, 4), None);
    }
}

struct ScatterBuf {
    until: u64,
    _buffer: ID3D12Resource,
    gpu_va: u64,
    data: usize,
    cap_bytes: u64,
}

struct HeapScatter {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    bufs: Mutex<Vec<ScatterBuf>>,
    // The copy queue waits here when a later heap drain falls back to copies.
    fence: ID3D12Fence,
    sent: AtomicU64,
    waited: AtomicU64,
}

static HEAP_SCATTER: OnceLock<Option<HeapScatter>> = OnceLock::new();

fn heap_scatter_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_HEAP_SCATTER")
            .is_ok_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    })
}

impl HeapScatter {
    fn init(host: &Host) -> Option<Self> {
        let made = (|| -> windows::core::Result<Self> {
            use windows::core::s;
            let bytes = compile(HEAP_SCATTER_HLSL, s!("main"), s!("cs_5_1"))?;
            let root = root_signature_from_params(
                &host.device,
                &[
                    root_param_constants(0, 2),
                    root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                    root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
                    root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                ],
            )?;
            // SAFETY: compiled bytecode and root signature live through the call.
            unsafe {
                let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })?;
                let fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                Ok(Self {
                    root,
                    pso,
                    bufs: Mutex::new(Vec::new()),
                    fence,
                    sent: AtomicU64::new(0),
                    waited: AtomicU64::new(0),
                })
            }
        })();
        match made {
            Ok(s) => {
                tracing::info!("heap scatter: compute shader ready (replaces batched CopyBufferRegion for fed heap)");
                Some(s)
            }
            Err(e) => {
                tracing::warn!(error = %e, "heap scatter: unavailable, falling back to copy queue");
                None
            }
        }
    }

    /// Under the submission lock. Publish only after the scatter lists go
    /// to graphics, so a copy-queue wait cannot hold up those same lists.
    fn signal(&self, host: &Host) {
        let value = self.sent.load(Ordering::Relaxed) + 1;
        // SAFETY: our graphics queue and the scatter fence.
        if let Err(e) = unsafe { host.queues[crate::queues::GRAPHICS].Signal(&self.fence, value) } {
            fail(format_args!("heap scatter could not be followed by a signal ({e})"));
        }
        self.sent.store(value, Ordering::Relaxed);
    }

    /// Under the submission lock. Preserve last-writer-wins across drains
    /// when the earlier one went to graphics and this one uses the copy queue.
    fn before_heap_copy(&self, host: &Host) {
        let value = self.sent.load(Ordering::Relaxed);
        if value <= self.waited.load(Ordering::Relaxed) {
            return;
        }
        // SAFETY: the signal is already on graphics before this wait.
        if unsafe { self.fence.GetCompletedValue() } < value
            && let Err(e) = unsafe { host.copy_queue.Wait(&self.fence, value) }
        {
            fail(format_args!("the copy queue could not wait for heap scatter ({e})"));
        }
        self.waited.store(value, Ordering::Relaxed);
    }

    fn acquire(&self, host: &Host, number: u64, need_bytes: u64) -> Option<(u64, *mut u8)> {
        let finished = FINISHED.load(Ordering::Acquire);
        let mut bufs = self.bufs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buf) = bufs.iter_mut().find(|b| b.until <= finished && b.cap_bytes >= need_bytes) {
            buf.until = number;
            return Some((buf.gpu_va, buf.data as *mut u8));
        }
        if bufs.len() >= 8 {
            bufs.retain(|b| b.until > finished || b.cap_bytes >= need_bytes);
        }
        drop(bufs);
        let cap = need_bytes.max(256 * 1024).next_multiple_of(256 * 1024);
        let (buffer, data) = host.upload_buffer(Pool::Upload, cap)?;
        name(&buffer, || "heap scatter entries".into());
        // SAFETY: a live upload buffer.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        let mut bufs = self.bufs.lock().unwrap_or_else(|e| e.into_inner());
        bufs.push(ScatterBuf { until: number, _buffer: buffer, gpu_va, data: data as usize, cap_bytes: cap });
        Some((gpu_va, data))
    }
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, a group of 64 threads per 64 KiB piece (cut at
/// multiples of 64 KiB of title memory, as `Shadow::card_piece` cuts
/// them): `differs` gets a dword per piece, 1 where a byte differs. The
/// constants: the first piece, where the copy starts in its piece 0, the
/// copy's buffer in bytes (a multiple of 64 KiB), the pieces, the first
/// piece's dword in `differs` in bytes, and 0 (the hashes are stored) or
/// else compared with those stored (2: and then stored). `hashes` holds
/// 16 bytes per piece: the hash of its bytes when they were last sent up
/// (or hashed whole, the first time). The offsets are widened to 16 bytes;
/// buffers are multiples of 64 KiB, and a piece flagged for a byte just
/// outside the range costs a fetch that finds nothing.
///
/// The threads take the piece's 16-byte steps in turn, 64 each, and their
/// hashes are summed. One thread per piece made 4,096 loads one after the
/// other, so a pass took milliseconds however few its pieces, and a wide
/// one left the card's load units waiting. A change in the steps of one
/// thread always changes that thread's hash; the last mixing keeps changes
/// in several threads from cancelling out in the sum.
/// Written with structured buffers of dwords, the root signature
/// [`card_compare_root_signature`]'s, a group's hashes summed by its first
/// thread from shared memory, no atomics there: the author's
/// `ByteAddressBuffer`/`Load4` form and embedded root signature are not
/// taken by Wine's own compiler (vkd3d-shader, `D3DCOMPILER_DLL=`); under Wine
/// Microsoft's is loaded. Whether Wine's takes the shared memory and
/// the group barrier is not checked. A compile failure turns copies in the
/// card's memory off (`make_card_work`).
/// shortcut: the final mixing is not one-to-one, so a change in one thread's
/// steps changes its hash before that mixing, not certainly after it.

pub(crate) const CARD_COMPARE_WIDE: &str = r#"
cbuffer Span : register(b0) {
    uint first;
    uint skew;
    uint size;
    uint pieces;
    uint out_at;
    uint compare;
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> hashes : register(u0);
RWStructuredBuffer<uint> differs : register(u1);
groupshared uint4 part[64];
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint piece = first + group.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) ^ ((t + 1u) * 0x9E3779B1u);
    [loop]
    for (uint at = lo + t * 16u; at < hi; at += 1024u) {
        uint w = at / 4u;
        uint4 v = uint4(now[w], now[w + 1u], now[w + 2u], now[w + 3u]);
        h = (h ^ v) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    // Two rounds in which every word goes into every other.
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h += h.yzwx;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h += h.zwxy;
    h ^= h >> 16;
    part[t] = h;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0u || group.x >= pieces) return;
    uint4 all = uint4(0u, 0u, 0u, 0u);
    [loop]
    for (uint i = 0u; i < 64u; i++) {
        all += part[i];
    }
    uint hw = piece * 4u;
    if (compare != 0u) {
        uint4 old = uint4(hashes[hw], hashes[hw + 1u], hashes[hw + 2u], hashes[hw + 3u]);
        differs[(out_at / 4u) + group.x] = any(all != old) ? 1u : 0u;
        if (compare == 2u) {
            hashes[hw] = all.x;
            hashes[hw + 1u] = all.y;
            hashes[hw + 2u] = all.z;
            hashes[hw + 3u] = all.w;
        }
    } else {
        hashes[hw] = all.x;
        hashes[hw + 1u] = all.y;
        hashes[hw + 2u] = all.z;
        hashes[hw + 3u] = all.w;
    }
}
"#;

/// Whether the pieces a flight's compare flags come down to the PC inside
/// the flight itself: with [`late`].
///
/// With the relay the thread that lands flights fetched the flagged pieces
/// with a list of its own on the host's queue, the one the submitting
/// thread keeps filling: the fetch ran behind every flight sent meanwhile.
/// Measured on an RTX 3070 Laptop: 140.9 ms a frame of that thread waiting
/// for fetches, for 63 pieces (3.2 MB) in about five fetches, some 28 ms a
/// fetch spent queued behind newer flights; and the submitting thread
/// waited 81.7 ms a frame in "title memory read" settles for that thread.
///
/// So the compare's list does the fetch: right behind the
/// compare, [`CARD_FETCH`] copies each piece it flagged into a slot of a
/// buffer in the PC's memory ([`CardInflight`]), so when the flight's fence
/// is reached its bytes are there, and the landing merges them
/// (`Shadow::card_merge_relay`) with no list, signal or wait of its own.
/// The merge's "fetched after" is the flight's own send number
/// (`CardPlan::sent_as`): see [`Host::relay_card_back`] for why that is
/// exact and when a landing falls back to the old fetch.
///
/// One run (RTX 5090, fetching inside flights): 1,446 pieces (89 MB) a frame merged with no
/// fetch of their own, none fetched the old way, none overflowing the
/// slots; the relay's waits for fetches went from 78.8 ms a frame (in an earlier run) to
/// 0, the settles for title memory read from 77 to 44 ms a frame, the frame
/// from 255-310 ms to 210-232 ms, the picture right. What it costs where
/// nothing is flagged: one dispatch of one group per compared piece, behind
/// the compare in the same list, that writes the piece's table entry.
fn inflight_fetch() -> bool {
    late()
}

/// The bytes of the PC's memory pieces fetched inside flights go to
/// ([`inflight_fetch`]): 64 MiB, 1,024 slots ([`inflight_slots`]). A
/// flight whose flagged pieces find no free slot lands the old way.
const INFLIGHT_FETCH_BYTES: u64 = 64 << 20;

/// A slot of [`CARD_FETCH`]: a 64 KiB piece as the compare cuts it, widened
/// to 16 bytes at both ends (one more 16-byte step where the copy does not
/// start at a multiple of 16 in its piece).
pub(crate) const INFLIGHT_SLOT: u64 = (64 << 10) + 16;

/// The slots for `bytes` asked of [`INFLIGHT_FETCH_BYTES`]: one per 64 KiB,
/// rounded down to a power of two (at least 1, at most 2^15: the shader's
/// byte offsets into the slots are 32-bit), so that
/// `ticket % slots` runs on without a jump when the 32-bit ticket wraps
/// (2^32 is a multiple of it; with 1,023 slots it would jump by 4 and two
/// tickets in the air could share a slot). The buffer is `slots` times
/// [`INFLIGHT_SLOT`], a little over `bytes`.
pub(crate) fn inflight_slots(bytes: u64) -> u32 {
    let wanted = (bytes >> 16).clamp(1, 1 << 15);
    1u32 << (63 - wanted.leading_zeros())
}

/// [`CARD_FETCH`]'s table entry for a piece the compare did not flag.
pub(crate) const INFLIGHT_NONE: u32 = 0xffff_ffff;

/// Where piece `i` of `span` starts in its [`CARD_FETCH`] slot, as an
/// offset of the copy: the compare's lower bound of the piece, widened down
/// to 16 bytes ([`CARD_COMPARE_WIDE`], before clamping to the declared range).
/// What `Shadow::card_piece` gives for the piece lies at or above it, and
/// within [`INFLIGHT_SLOT`] of it.
pub(crate) fn inflight_piece_from(span: &crate::shadow::CardSpan, i: u32) -> usize {
    let lo = (span.first + i) as usize * 65536;
    let lo = lo.saturating_sub(span.skew as usize);
    lo & !15
}

/// Whether the ticket `k` of [`CARD_FETCH`]'s counter gets a slot, with
/// every ticket below `floor` landed and `slots` slots: the slot is
/// `k % slots`. The tickets of flights still in the air are at or above
/// `floor` (they are taken in the order the compares run, which is the
/// line's: two compares on different host queues are ordered by a wait,
/// [`meet`]; and flights land in the line's order), so two that get a
/// slot are fewer than `slots` apart and never share one. The arithmetic
/// of the shader.
pub(crate) fn inflight_gets_slot(k: u32, floor: u32, slots: u32) -> bool {
    k.wrapping_sub(floor) < slots
}

/// The fetch inside a flight ([`inflight_fetch`]), run in the compare's list
/// right behind the compare of a declared range (a UAV barrier between):
/// one group per piece (looping where a range has more than 65,535); where
/// `differs` flags the piece, its first thread takes a ticket of the
/// counter (`table`'s dword 0) and, if [`inflight_gets_slot`], the group
/// copies the piece, cut and widened as the compare hashes it, into slot
/// `ticket % slots` of `fetched`. Every piece's entry in `table` (dword 1 +
/// its dword in `differs`) is written: the ticket, also one that got no
/// slot (the landing repeats the test with the plan's `landed`), or
/// [`INFLIGHT_NONE`].
/// Written as [`CARD_COMPARE_WIDE`] is (structured buffers of dwords, the root
/// signature [`card_fetch_root_signature`]'s), not as the author's
/// `ByteAddressBuffer` form with an embedded root signature, which Wine's
/// own compiler does not take.
pub(crate) const CARD_FETCH: &str = r#"
#define SLOT 65552u
#define NONE 0xffffffffu
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint landed;   // every ticket below it is landed
    uint slots;    // slots of `fetched`
    uint groups;   // groups dispatched
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> differs : register(u0);
RWStructuredBuffer<uint> table : register(u1);
RWStructuredBuffer<uint> fetched : register(u2);
groupshared uint ticket;
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    [loop]
    for (uint i = group.x; i < pieces; i += groups) {
        if (t == 0u) {
            uint entry = NONE;
            if (differs[(out_at / 4u) + i] != 0u) {
                uint k;
                InterlockedAdd(table[0], 1u, k);
                entry = k;
            }
            table[1u + (out_at / 4u) + i] = entry;
            ticket = entry;
        }
        GroupMemoryBarrierWithGroupSync();
        uint k = ticket;
        GroupMemoryBarrierWithGroupSync();
        if (k != NONE && (k - landed) < slots) {
            uint piece = first + i;
            uint lo = piece * 65536u;
            lo = lo > skew ? lo - skew : 0u;
            uint hi = min((piece + 1u) * 65536u - skew, size);
            lo = lo & ~15u;
            hi = (hi + 15u) & ~15u;
            uint into = (k % slots) * (SLOT / 4u);
            [loop]
            for (uint at = lo + t * 16u; at < hi; at += 1024u) {
                uint w = at / 4u;
                uint d = into + (at - lo) / 4u;
                fetched[d] = now[w];
                fetched[d + 1u] = now[w + 1u];
                fetched[d + 2u] = now[w + 2u];
                fetched[d + 3u] = now[w + 3u];
            }
        }
    }
}
"#;

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results, if compared.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`late`], the number of this plan's send of changed ranges
    /// (`QUEUE_ORDER`); else 0.
    sent_as: u64,
    /// Whether the compare's list fetches the flagged pieces itself
    /// ([`inflight_fetch`]): every compared range has its [`CARD_FETCH`].
    inflight: bool,
    /// The `CardInflight::landed` its [`CARD_FETCH`] was told: which of its
    /// tickets got a slot ([`inflight_gets_slot`]).
    inflight_landed: u32,
}

/// One dispatch of CARD_COMPARE_WIDE and, when enabled, CARD_FETCH.
/// Only GPU work is joined (Xyzstk, larpcity/larp#3392). Each CardRange
/// still lands just its own bytes, even when it shares a flag and ticket.
struct CardCompare {
    /// Index of the first CardRange for this shadow in the plan.
    owner: usize,
    first: u32,
    skew: u32,
    pieces: u32,
    at: u32,
}

impl CardCompare {
    /// The compare and fetch must address the same pieces and result dwords.
    fn constants(&self, size: u64) -> [u32; 5] {
        [self.first, self.skew, size as u32, self.pieces, self.at * 4]
    }
}

struct CardCompares {
    runs: smallvec::SmallVec<[CardCompare; 4]>,
    next: u32,
    capacity: u32,
}

impl CardCompares {
    fn new(taken: u32, bytes: u64) -> Self {
        Self {
            runs: smallvec::SmallVec::new(),
            next: taken,
            // The shaders take a byte offset, the CPU indexes dwords.
            capacity: (bytes.min(u64::from(u32::MAX)) / 4) as u32,
        }
    }

    /// Ranges arrive in address order per shadow, so only the last run
    /// can overlap or touch. Reserve the entire span or leave it for the
    /// unconditional fetch, without consuming any additional flags.
    fn add(&mut self, owner: usize, span: &crate::shadow::CardSpan, twin: bool) -> Option<u32> {
        // Both shaders form the exclusive piece end in 32-bit bytes.
        // This also bounds the dispatch (card copies are below 1 GiB).
        if !twin || span.pieces == 0 || span.first.checked_add(span.pieces)? > 65_535 {
            return None;
        }
        let last = self.runs.last_mut().filter(|run| {
            run.owner == owner
                && run.skew == span.skew
                && (run.first..=run.first + run.pieces).contains(&span.first)
        });
        let at = match &last {
            Some(run) => run.at + (span.first - run.first),
            None => self.next,
        };
        let end = at.checked_add(span.pieces)?;
        if end > self.capacity {
            return None;
        }
        if let Some(run) = last {
            run.pieces = run.pieces.max(end - run.at);
        } else {
            self.runs.push(CardCompare {
                owner,
                first: span.first,
                skew: span.skew,
                pieces: span.pieces,
                at,
            });
        }
        self.next = self.next.max(end);
        Some(at)
    }
}

#[cfg(test)]
mod card_compare_tests;

/// What made a copy or fill step (`Step::Copy`, `Step::Fill`), for the
/// steps' counts (`crate::safecopy::steps_line`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StepFrom {
    /// The title's buffer-region copy (`list.rs`, `copy_buffer_region`).
    CopyRegion,
    /// The title's copy of a whole buffer (`list.rs`, `copy_resource`).
    CopyResource,
    /// A constant buffer view in a descriptor table (`draw.rs`).
    FillTable,
    /// A root constant buffer view not on 256 bytes (`draw.rs`,
    /// `root_view`).
    FillRoot,
    /// A block the list handed out to the title (`draw.rs`,
    /// `upload_view`).
    FillUpload,
    /// A texture copy's source footprint in a buffer (`list.rs`).
    FillFootprint,
}

impl StepFrom {
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 6;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ALL: [StepFrom; Self::N] =
        [Self::CopyRegion, Self::CopyResource, Self::FillTable, Self::FillRoot, Self::FillUpload, Self::FillFootprint];

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::CopyRegion => "title buffer-region copies",
            Self::CopyResource => "title whole-buffer copies",
            Self::FillTable => "fills for table constant views",
            Self::FillRoot => "fills for root constant views not on 256 bytes",
            Self::FillUpload => "fills of upload blocks",
            Self::FillFootprint => "fills of texture copy footprints",
        }
    }
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes, what made
    /// it): the title's buffer copies, which later refreshes must see.
    Copy(usize, usize, usize, StepFrom),
    /// A copy of title memory into the list's own upload memory
    /// (destination, source, bytes, what made it).
    Fill(usize, usize, usize, StepFrom),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes. With who asked (diagnostics, `crate::askwhy`).
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize, Ask),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, reading title memory `(address, bytes)`.
    HostRead(usize, usize, Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings exactly a range (address, bytes) of a buffer's host copy up
    /// to date, copied whole from title memory with nothing asked of the
    /// guards: a root view read by the engine's size (`crate::rootsize`).
    /// The checks of submissions sent ahead ([`late`]) take it as a read of
    /// title memory, as they take a `Refresh`; it is never done on the card
    /// behind the flights ([`plan_card_order`]).
    Exact(std::sync::Arc<crate::shadow::Shadow>, usize, usize, Ask),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    /// Sorted union of this recording's Step::GpuWrite ranges. Promoted
    /// bindings can check these without scanning every refresh and fill.
    gpu_writes: Vec<(usize, usize)>,
    uploads: Vec<ID3D12Resource>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// The objects of `kept`, by interface pointer: each is kept once
    /// however often the list's commands name it.
    kept_ids: FastSet<usize>,
    /// Host copies whose card buffer is the layer's that the list's commands
    /// read or write, each once, by pointer ([`HostList::hold_copy`]).
    copies_held: FastMap<usize, std::sync::Arc<crate::shadow::Shadow>>,
    /// What else the list's commands need alive until it has run: a DLSS
    /// feature it evaluated (`crate::dlss`).
    held: Vec<Box<dyn std::any::Any + Send>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: FastSet<(usize, usize, usize)>,
    /// Textures the list has used ([`HostList::first_use`]).
    textures: FastSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// For `crate::copyback`: the textures the list moved into a write
    /// state, by resource, with their host copies.
    wrote: FastMap<usize, std::sync::Arc<crate::resource::HostTexture>>,
    /// For `crate::copyback`: the copies into textures' readback buffers
    /// recorded behind the list's submission, counted once it has run.
    texture_backs: Vec<crate::copyback::Back>,
    /// For `crate::copyback`: the ranges of readback objects the list
    /// declared written, grouped by the copy for each generation.
    readbacks: Vec<crate::copyback::readbacks::Writes>,
    /// For `crate::copyback`: the copies of readback objects recorded
    /// behind the list's submission, landed once it has run.
    readback_backs: Vec<crate::copyback::readbacks::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The bytes of the indirect scratch buffer the clamps of this
    /// recording wrote, from its start ([`HostList::indirect_slot`]).
    indirect_used: u64,
    /// Buffer objects (`crate::bufobj`) the list used while a write lock
    /// on them was open, each once: their bytes go up at its submission.
    open_uses: Vec<std::sync::Arc<crate::bufobj::Object>>,
    /// Fills of table constant views done at the list's close instead of
    /// as steps (`crate::fillclose`).
    at_close: crate::fillclose::AtClose,
    /// Diagnostics: the constants the list reads in the heap view, and
    /// their bytes at its submission (`crate::constcheck`).
    #[cfg(feature = "diagnostics")]
    heap_constants: crate::constcheck::Held,
    /// Diagnostics, with the fed heap's check: the ranges of the fed heap
    /// the list's binds read, compared at its submission with what went up
    /// (`crate::heapfeed::Reads`).
    #[cfg(feature = "diagnostics")]
    fed_reads: crate::heapfeed::Reads,
    /// The list ends at a bottom-of-pipe value write that a queue may wait
    /// for (`crate::list`'s cut at such a write): its submission signals
    /// the host queue's fence right behind it ([`Host::submit`]).
    ends_at_write: bool,
}

/// Batched handle for deferring multiple buffer refreshes / owned holds under one
/// [`HostList::deferred`] lock acquisition.
pub(crate) struct DeferredRefreshBatch<'a> {
    deferred: &'a mut Deferred,
    held_lately: &'a HeldLately,
}

impl DeferredRefreshBatch<'_> {
    #[inline]
    pub(crate) fn refresh(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: u64, len: u64, ask: Ask) {
        let len = len.min(shadow.left(address)) as usize;
        let address = address as usize;
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if self.deferred.refreshed.insert(key) {
            self.deferred.copies.push(Step::Refresh(shadow.clone(), address, len, ask));
        }
    }

    #[inline]
    pub(crate) fn hold_plain(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        let lately = &self.held_lately[held_lately_set(copy)];
        if lately.contains(copy) {
            #[cfg(feature = "diagnostics")]
            crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::COPIES_HELD_AGAIN, 1);
            return;
        }
        let first = match self.deferred.copies_held.entry(copy) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(shadow.clone());
                true
            }
            std::collections::hash_map::Entry::Occupied(_) => false,
        };
        lately.remember(copy);
        #[cfg(feature = "diagnostics")]
        {
            use crate::descriptor::host::drawstat;
            drawstat::add(if first { drawstat::COPIES_HELD } else { drawstat::COPIES_HELD_AGAIN }, 1);
        }
        let _ = first;
    }
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }
}

impl Deferred {
    fn note_gpu_write(&mut self, address: usize, len: usize) {
        let end = address.saturating_add(len);
        if address >= end {
            return;
        }
        let ranges = &mut self.gpu_writes;
        let first = ranges.partition_point(|&(_, b)| b < address);
        let after = first + ranges[first..].partition_point(|&(a, _)| a <= end);
        if first == after {
            ranges.insert(first, (address, end));
        } else {
            ranges[first] = (address.min(ranges[first].0), end.max(ranges[after - 1].1));
            ranges.drain(first + 1..after);
        }
    }

    /// What dropping it and taking a new one did, keeping the containers'
    /// capacity ([`Reuse`]): the counts of [`Drop`] first, then each field
    /// in the order of its declaration, the order they were dropped in.
    fn clear(&mut self) {
        let Deferred {
            copies,
            gpu_writes,
            uploads,
            upload_bytes,
            kept,
            kept_ids,
            copies_held,
            held,
            refreshed,
            textures,
            writes,
            backs,
            wrote,
            texture_backs,
            readbacks,
            readback_backs,
            budget_zeroed,
            indirect_used,
            open_uses,
            at_close,
            #[cfg(feature = "diagnostics")]
            heap_constants,
            #[cfg(feature = "diagnostics")]
            fed_reads,
            ends_at_write,
        } = self;
        ALIVE[6].fetch_sub(uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(*upload_bytes, Ordering::Relaxed);
        copies.reuse();
        gpu_writes.reuse();
        uploads.reuse();
        *upload_bytes = 0;
        kept.reuse();
        kept_ids.reuse();
        copies_held.reuse();
        held.reuse();
        refreshed.reuse();
        textures.reuse();
        writes.reuse();
        backs.reuse();
        wrote.reuse();
        texture_backs.reuse();
        readbacks.reuse();
        readback_backs.reuse();
        *budget_zeroed = false;
        *indirect_used = 0;
        open_uses.reuse();
        at_close.reuse();
        #[cfg(feature = "diagnostics")]
        heap_constants.reuse();
        #[cfg(feature = "diagnostics")]
        fed_reads.reuse();
        *ends_at_write = false;
    }
}

/// The most bytes of capacity one container of a list's ([`Deferred`],
/// `crate::draw::State`) keeps across the list's reset; one that grew
/// past it is let go and starts empty, as every one did before. A list's
/// reset dropped every container, and each recording grew them again
/// (a run's profile: heap allocation 6% of the recording threads'
/// samples, with the vectors' and maps' growth among it). The bound keeps
/// one large recording from holding its memory for the run on a host list
/// that later records little (host lists move between the title's lists
/// through `crate::list`'s idle ones; rtoff1 had 887 alive), and bounds
/// what clearing a map costs (it walks the map's whole capacity). Not
/// measured: how large lists' containers grow.
pub(crate) const KEEP_BYTES: usize = 256 << 10;

/// The per-list maps' and sets' hasher: their keys are pointers,
/// addresses and small numbers the layer makes, each mixed once
/// (`crate::descriptor::stage::KeyHasher`) in place of SipHash.
pub(crate) type FastHash = std::hash::BuildHasherDefault<crate::descriptor::stage::KeyHasher>;
pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, FastHash>;
pub(crate) type FastSet<K> = std::collections::HashSet<K, FastHash>;

/// Emptied for the next use, with its capacity kept up to [`KEEP_BYTES`].
/// The elements are dropped in the same order either way.
pub(crate) trait Reuse {
    fn reuse(&mut self);
}

impl<T> Reuse for Vec<T> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<T>()) > KEEP_BYTES {
            *self = Vec::new();
        } else {
            self.clear();
        }
    }
}

impl<K, V, S: Default> Reuse for std::collections::HashMap<K, V, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<(K, V)>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl<K, S: Default> Reuse for std::collections::HashSet<K, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<K>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each:
/// always but in the timing run (`LARP_GPU_TIMING`, which waits for
/// every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in one run a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// So a queue's submission is sent and joins a line of "flights"
/// ([`Flight`]); the thread goes on to the next one while the card runs.
/// A thread of its own ([`relay_worker`]) lands flights as soon as the
/// card has run them, in the order they were sent and without the
/// submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. Where the title, or our own preparing, can observe what
/// the flights do, [`Host::settle`] waits until that thread has landed
/// what is in the air. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a read-back or
///    map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]); a read that runs no code of ours waits only
///    until the flights that declared that memory have landed, not for
///    everything in the air (the walls of the first room were found drawn
///    in every run with this and in fewer than half without it);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, the title wrote a page of it since it was last
///    copied, and the bytes the title changed cannot be put in beside the
///    flights' writes ([`stale_under_flights`], below);
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the flights hold [`LATE_MOST`] host lists: it waits until there are
///    fewer, not until there are none.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind the fence signal right after the list that ends at the
/// write (the flight's own signal for a write no wait had named when it
/// was recorded), which is the order the wait asks for.
///
/// With every settle done on the thread that holds the submission lock
/// (wait for everything in the air, copy back with the card standing, only
/// then go on preparing) the frame stayed a relay: the card worked about
/// 242 ms of it and one thread prepared, waited and copied back for about
/// 220. What makes landing on another thread safe is in
/// `crate::shadow`'s notes on the relay (ranges counted per flight; a merge that never
/// stores into memory the card may be writing; sends to card copies
/// numbered) and here: flights land in the order of [`LINE`] by one
/// thread, so a later flight's results never reach title memory before an
/// earlier flight's; the compare on the card stores the hash it made, so
/// each flight's compare flags exactly what changed since the compare
/// before it, however late the pieces are fetched; the fetch goes to the
/// queue under [`QUEUE_ORDER`], which says which sends of title bytes the
/// card had received when it ran.
///
/// Where the title wrote a page that lies in a range a flight's shaders
/// may write, the bytes the title changed are found (the page as it is now
/// against what the copy held when the flight was prepared) and put into
/// the copy, and only those: what the flight's shaders write beside them
/// stays (`Shadow::merge_under_writes`). The flights are settled for it
/// only where that cannot be done: memory that is not write-watched, or a
/// copy in the card's memory with more changed runs than a submission
/// should send up one by one. Settling there instead settled the flights
/// five times a frame of twelve in one run, each time with the card's work
/// still to wait for: 172 ms a frame of waiting were left of 200. What
/// differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
///
/// The present is no point where flights are settled either. The copy to
/// the back buffer is sent as a flight of its own (`Host::execute_own`, a
/// list of its own for each present in the air) and the swap chain is told
/// to present behind it; the queue's call returns, and the card finishes
/// the frame while the title records the next one. What is left out with
/// it: the look whether the presented frame is black (diagnostics; it
/// reads the frame back at once). A frame that is saved or listed is
/// presented the old way. Once every second and a half a submission
/// settles the flights all the same, for the sweep that lets idle host
/// objects go (it needs nothing in the air).
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_GPU_TIMING").is_none())
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`late`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`late`]): who waits for that looks
/// again, and the lander ([`lander`]) takes their lists.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`late`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// The relay's last fetch of card copies' pieces on the graphics queue
/// ([`Host::relay_card_back`]): its fence, the value signalled behind it,
/// and the value the compute queue was last told to wait for
/// ([`Host::behind_fetch`]). Set and read with [`QUEUE_ORDER`] held.
struct FetchMark {
    fence: ID3D12Fence,
    value: u64,
    told: u64,
}
// SAFETY: a D3D12 fence (free-threaded).
unsafe impl Send for FetchMark {}
static RELAY_FETCH: Mutex<Option<FetchMark>> = Mutex::new(None);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`late`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the last frame-rate line, with [`inflight_fetch`]: pieces merged
/// from the slots their flights fetched them to, their bytes, landings that
/// went the old way because a plan's pieces overflowed the slots, and
/// landings that fetched the old way (for any reason, overflow too).
static INFLIGHT_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// After a fetch the old way taken with the queue's count at `after`, for
/// plans whose highest send is `landed`: up to which send the notes of
/// sends to card copies may go (`crate::shadow::relay_fetched`).
///
/// Without [`inflight_fetch`] every later merge is of a later fetch, whose
/// count is `after` or more: notes up to `after` are of no use, as before.
/// With it, a flight still in the air, sent before the fetch, merges its
/// own slot with "fetched after" its own send, which may be below `after`:
/// it needs the notes of the sends between, or it takes the title's bytes
/// that went up in them for its shaders' writes and puts its older card
/// bytes over them. (Flights 5, 6, 7 in the air; 5 lands the old way with
/// the count at 7; a title byte went up in send 7 into a piece 6's shaders
/// write; 6 lands from its slot, which holds that byte from before send 7.)
/// So the mark goes only to the landed plans' highest send: every flight
/// still to land was sent after it, and every later fetch the old way
/// takes a count at least that high. (`CardInflight::brought` is another
/// matter: the card's bytes the fetch put in the CPU's side, not the
/// title's.)
pub(crate) fn fallback_fetched_mark(inflight: bool, after: u64, landed: Option<u64>) -> u64 {
    match (inflight, landed) {
        (false, _) => after,
        (true, Some(landed)) => landed.min(after),
        (true, None) => 0,
    }
}

/// The landed mark of [`CARD_FETCH`]'s tickets after ticket `k` landed: one
/// past `k` if that is ahead of `landed`, in wrapping order (tickets in the
/// air are always within 2^31 of the mark), else `landed`.
pub(crate) fn inflight_raise(landed: u32, k: u32) -> u32 {
    let next = k.wrapping_add(1);
    if (next.wrapping_sub(landed) as i32) > 0 { next } else { landed }
}

/// With [`inflight_fetch`], after a landing merged (either way): the tickets
/// these plans' fetches took are landed, and their slots may be written
/// over. Plans land in the line's order and tickets are taken in the
/// order the compares run (a UAV barrier opens every compare's list, and
/// two compares on different host queues are ordered by a wait, [`meet`]),
/// which is the line's, so every ticket of a plan in the air is ahead of
/// these.
///
/// The counter is never reset and wraps after 2^32 tickets: the mark is
/// raised in wrapping order ([`inflight_raise`]), and the slots are a power
/// of two, so `k % slots` runs on across the wrap. shortcut: ticket
/// 0xffff_ffff reads as [`INFLIGHT_NONE`]; a flagged piece that draws it
/// copies nothing and its landing goes the old way, once every 2^32.
fn inflight_tickets_landed(plans: &[&CardPlan]) {
    let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = work.as_mut() else {
        return;
    };
    let dwords = (work.differs.2 / 4) as usize;
    let Some(inflight) = work.inflight.as_mut() else {
        return;
    };
    // SAFETY: the mapping of the tickets; these plans' fetches have run.
    let table = unsafe { std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords) };
    for plan in plans.iter().filter(|p| p.inflight) {
        for r in plan.ranges.iter().filter(|r| r.compared) {
            for p in 0..r.span.pieces {
                if let Some(&k) = table.get((r.at + p) as usize)
                    && k != INFLIGHT_NONE
                {
                    inflight.landed = inflight_raise(inflight.landed, k);
                }
            }
        }
    }
    // Every flight still to land was sent after these: what fetches the old
    // way brought up to them concerns none of them.
    if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
        inflight.brought.retain(|b| b.3 > last);
    }
}

/// Of the line's things in order (a flight: its host queue and the value
/// signalled on that queue's fence behind it; a write or a signal behind a
/// flight: `None`): how many, from the front, can be landed when the card
/// has reached `completed` on each queue's fence: everything ahead of the
/// first flight it has not run. A later flight never lands before an
/// earlier one, whichever queue each ran on, and what follows a flight (its
/// bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<(usize, u64)>], completed: [u64; 2]) -> usize {
    line.iter().position(|f| f.is_some_and(|(q, f)| f > completed[q])).unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`late`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range: all of them
/// flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> std::collections::HashSet<(usize, u32)> {
    flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect()
}

/// The most host lists in the air before the submitting thread waits for
/// fewer (128 stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, in three runs;
/// 32 settled the flights three times a
/// frame in one run and 64 still 1.3-1.7 times in another, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before.
const LATE_MOST: usize = 256;

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// Per host copy, ranges (address, end) a submission's card copies wrote
/// from another host copy ([`refresh_late`]), and that copy: kept closed
/// to the copy's refreshes until the submission lands, with nothing put
/// back into title memory from them (the other copy's own flight puts the
/// same bytes there). Until then they count as that other copy's writes
/// in the air.
type Closed = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>, std::sync::Arc<crate::shadow::Shadow>);

/// What flights' [`Closed`] ranges add to the line: (address, end) and
/// (owner, address, end), the owner the copy the bytes came from.
fn closed_in_line(closed: &[Closed]) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    closed
        .iter()
        .flat_map(|(_, ranges, from)| ranges.iter().map(move |&(a, b)| (std::sync::Arc::as_ptr(from) as usize, a, b)))
}

/// A landed flight's declared ranges released: each declared range of a
/// copy once ([`crate::shadow::Shadow::copy_back_done`]), whether its
/// shaders write it (`back`), its card copies do ([`Closed`]), or both.
///
/// Each submission that declares a range counts once in the copy's
/// flights' counts, however it declares it (`writing` or `closing`, any
/// number of times). The landing released `back` and then each `Closed`
/// group: a range in both (a title buffer copy done on the card,
/// [`copy_late`], whose destination is also a piece of a refresh done on
/// the card, [`refresh_late`]) or in two groups was released twice, and
/// with another flight in the air holding it too, that flight's hold went
/// with it: the range open to refreshes (title bytes over what its
/// shaders write), its bytes taken again for a later snapshot, and with
/// nothing else declared the snapshot given back while that flight was
/// still to be compared with it.
///
/// The pages a flight's card copies wrote from another copy ([`Closed`])
/// keep that copy's bytes, and stay noted current, until the title writes
/// them: where the other copy's bytes were not the title's (bytes of it
/// the write watch did not flag, a merge left with title memory not
/// there), nothing takes the title's again.
///
/// With diagnostics, each range that is no longer held though a flight
/// still in the air declared it is said (`crate::shadow::RACE` 0), and
/// ranges that were released twice are counted (1) either way.
fn release(flight: &Flight) {
    let mut all: Vec<Declared> = flight.back.clone();
    for (shadow, ranges, _) in &flight.closed {
        match all.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
            Some((_, list)) => {
                for range in ranges {
                    if list.contains(range) {
                        let number = flight.number;
                        crate::shadow::race(1, || format!("flight {number}: {range:x?} both written and closed, or closed twice"));
                    } else {
                        list.push(*range);
                    }
                }
            }
            None => all.push((shadow.clone(), ranges.clone())),
        }
    }
    for (shadow, ranges) in &all {
        shadow.copy_back_done(ranges);
    }
    #[cfg(feature = "diagnostics")]
    {
        let open: Vec<(&std::sync::Arc<crate::shadow::Shadow>, (usize, usize))> = all
            .iter()
            .flat_map(|(shadow, ranges)| ranges.iter().map(move |&range| (shadow, range)))
            .filter(|(shadow, range)| !shadow.holds(*range))
            .collect();
        if open.is_empty() {
            return;
        }
        let line = line();
        for (shadow, range) in open {
            let held = line.line.iter().find_map(|item| match item {
                Late::Run(f)
                    if f.back.iter().any(|(s, r)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range))
                        || f.closed.iter().any(|(s, r, _)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range)) =>
                {
                    Some(f.number)
                }
                _ => None,
            });
            if let Some(later) = held {
                let number = flight.number;
                crate::shadow::race(0, || format!("flight {number} released {range:x?}, which flight {later} in the air declared"));
            }
        }
    }
}

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    /// The host queue its lists went to (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    queue: usize,
    fence: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// Ranges its card copies wrote from other copies ([`Closed`]).
    closed: Vec<Closed>,
    /// Title memory ranges written by its texture read-backs on landing.
    backs: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes: address, what, bytes, and the value of
    /// its host queue's fence signalled behind the list that holds the
    /// write (at most `fence`: a list that ends at a write a queue may wait
    /// for ends a group of the submission's lists, [`Host::submit`]).
    writes: Vec<(usize, crate::queue::Written, usize, u64)>,
    /// What its lists touch, for the other host queue's work sent while
    /// it may run.
    touch: Option<FlightTouch>,
    /// The marks of its lists of the layer's own (`crate::cardzones`).
    layers: Vec<crate::cardzones::Layer>,
    /// How its lists were sent (`crate::cardzones::sent_at`).
    sent_at: crate::cardzones::Sending,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The host queue its lists run on (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    queue: usize,
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    closed: Vec<Closed>,
    backs: Vec<(usize, usize)>,
    /// As [`Sent`]'s.
    touch: Option<FlightTouch>,
    /// As [`Sent`]'s, landed with its lists.
    layers: Vec<crate::cardzones::Layer>,
    /// As [`Sent`]'s.
    sent_at: crate::cardzones::Sending,
}

impl Flight {
    /// What this flight touches, materialized once on first cross-queue query.
    fn touch_ref(&self) -> Option<&Touch> {
        Some(self.touch.as_ref()?.get_or_build(|noted, from| {
            let runs: Vec<&HostList> = self.order.iter().map(|&i| self.lists[i].host()).collect();
            Touch::of(&runs, self.card.as_ref(), noted, from)
        }))
    }
}

/// What a flight's lists touch: materialized eagerly when the other queue has
/// flights in the air, or deferred until a cross-queue check actually inspects it.
enum FlightTouch {
    Ready(Box<Touch>),
    Pending {
        noted: PreludeNotes,
        from: u64,
        built: std::sync::OnceLock<Box<Touch>>,
    },
}

impl FlightTouch {
    fn get_or_build(&self, build: impl FnOnce(&PreludeNotes, u64) -> Touch) -> &Touch {
        match self {
            FlightTouch::Ready(t) => t,
            FlightTouch::Pending { noted, from, built } => built.get_or_init(|| Box::new(build(noted, *from))),
        }
    }
}

/// What a submission's own work beside the title's commands did, for the
/// order between the host queues: the title textures its copies of
/// textures read back (`crate::copyback::behind`) took to a copy layout
/// and back (by host copy), and the host copies its fills on the card
/// read.
#[derive(Default)]
struct PreludeNotes {
    moves: Vec<usize>,
    read: Vec<usize>,
}

/// A texture as a submission uses it ([`Touch`]).
#[derive(Clone, Copy)]
struct TexUse {
    /// A list writes it ([`Named`]'s); else the lists only read it or
    /// state its layout.
    write: bool,
    /// The layer takes it to a copy layout and back behind the lists, for
    /// the copy of a texture read back (`crate::copyback::behind`): the
    /// one layout change that is not the title's.
    bracket: bool,
}

/// Keep the first range for a host copy in the map itself. Only a gap
/// between ranges needs a separate allocation.
enum TouchRanges {
    One((usize, usize)),
    Many(Vec<(usize, usize)>),
}

impl TouchRanges {
    fn push(&mut self, (from, to): (usize, usize)) {
        match self {
            Self::One((a, b)) if from <= *b && *a <= to => {
                *a = (*a).min(from);
                *b = (*b).max(to);
            }
            Self::One(first) => {
                let mut ranges = Vec::with_capacity(4);
                ranges.extend([*first, (from, to)]);
                *self = Self::Many(ranges);
            }
            Self::Many(ranges) => ranges.push((from, to)),
        }
    }

    fn join(&mut self) {
        if let Self::Many(ranges) = self {
            join_ranges(ranges, []);
            // A later range may have bridged the gaps. The flight keeps
            // these ranges until the card has finished the submission.
            if let [one] = ranges.as_slice() {
                *self = Self::One(*one);
            } else {
                ranges.shrink_to_fit();
            }
        }
    }
}

impl std::ops::Deref for TouchRanges {
    type Target = [(usize, usize)];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::One(range) => std::slice::from_ref(range),
            Self::Many(ranges) => ranges,
        }
    }
}

/// What a submission's lists and the layer's work in them touch, as far as
/// the layer tracks it: the textures they name and those the layer takes
/// to a copy layout, the ranges of host copies they bring up to date
/// and those their shaders and card copies write, what the layer's copies
/// on the card read, the copies of memory the GPU owns they name, the
/// copies their compare in the card's memory reads, the copies their fills
/// on the card read. What shaders read through views they pick from a heap
/// by a computed index is not in it.
#[derive(Default)]
struct Touch {
    textures: FastMap<usize, TexUse>,
    /// By host copy (its pointer): title address ranges, sorted and joined.
    reads: FastMap<usize, TouchRanges>,
    writes: FastMap<usize, TouchRanges>,
    /// What the layer's copies on the card read ([`HostList::card_constants`],
    /// the card copies of [`refresh_late`]).
    steps: FastMap<usize, TouchRanges>,
    /// Copies of memory the GPU owns and buffer objects the lists name
    /// (read or written: not told apart).
    held: FastSet<usize>,
    /// The host copies the compare in the card's memory reads.
    card: FastSet<usize>,
    /// The host copies the fills of [`fill_late`] read in the preludes.
    fills: FastSet<usize>,
    /// Whether any list in this submission read or wrote host ray-tracing
    /// acceleration structures / positions pools (larp #5507).
    rt_read: bool,
    rt_write: bool,
    /// The value of its host queue's fence signalled last before its
    /// lists: its marks (the signals behind its groups,
    /// [`Host::send_groups`]) and its fence are above it, and no other
    /// signal of that queue lies between them ([`bracketed`]).
    from: u64,
}

impl Touch {
    /// Of the lists `runs` of a submission, with its compare `card` and
    /// what its own work did, `noted`; `from`, its host queue's fence value
    /// signalled last before its lists.
    fn of(runs: &[&HostList], card: Option<&CardPlan>, noted: &PreludeNotes, from: u64) -> Touch {
        use std::sync::Arc;
        let mut t = Touch { from, ..Touch::default() };
        let add = |to: &mut FastMap<usize, TouchRanges>, shadow: usize, from: usize, end: usize| {
            use std::collections::hash_map::Entry;
            match to.entry(shadow) {
                Entry::Occupied(mut e) => e.get_mut().push((from, end)),
                Entry::Vacant(e) => {
                    e.insert(TouchRanges::One((from, end)));
                }
            }
        };
        for list in runs {
            t.rt_read |= list.rt_read.load(Ordering::Relaxed);
            t.rt_write |= list.rt_write.load(Ordering::Relaxed);
            if list.has_dirty(DIRTY_NAMED) {
                for (&key, n) in list.named.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    t.textures.entry(key).or_insert(TexUse { write: false, bracket: false }).write |= n.write;
                }
            }
            {
                let deferred = list.deferred();
                for step in &deferred.copies {
                    match step {
                        Step::Refresh(shadow, address, len, _) | Step::Exact(shadow, address, len, _) => {
                            add(&mut t.reads, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        Step::GpuWrite(shadow, address, len) => {
                            add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        _ => {}
                    }
                }
                for &key in deferred.copies_held.keys() {
                    t.held.insert(key);
                }
            }
            if list.has_dirty(DIRTY_CARD_DECLARED) {
                for (shadow, address, len) in list.card_declared.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
                }
            }
            if list.has_dirty(DIRTY_CARD_CLOSED) {
                for (shadow, address, len, from) in list.card_closed.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
                    add(&mut t.steps, Arc::as_ptr(from) as usize, *address, *address + *len);
                }
            }
            if list.has_dirty(DIRTY_CARD_READS) {
                for &(shadow, from, end) in list.card_reads.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    add(&mut t.steps, shadow, from, end);
                }
            }
        }
        // The layer's own: a texture taken to a copy layout and back.
        for &key in &noted.moves {
            t.textures.entry(key).or_insert(TexUse { write: false, bracket: false }).bracket = true;
        }
        t.fills.extend(noted.read.iter().copied());
        if let Some(plan) = card {
            t.card.extend(plan.ranges.iter().map(|r| Arc::as_ptr(&r.shadow) as usize));
        }
        for ranges in t.reads.values_mut().chain(t.writes.values_mut()).chain(t.steps.values_mut()) {
            ranges.join();
        }
        t
    }

    /// Whether the submission names host copy `shadow` at all.
    fn names(&self, shadow: usize) -> bool {
        self.held.contains(&shadow)
            || self.reads.contains_key(&shadow)
            || self.writes.contains_key(&shadow)
            || self.steps.contains_key(&shadow)
            || self.card.contains(&shadow)
            || self.fills.contains(&shadow)
    }
}

/// What a submission and a flight of the other host queue the card may
/// still run share ([`meet`]).
#[derive(Default)]
struct Shared {
    /// The submission's work goes behind the flight.
    order: bool,
    /// Of that, a texture one of the two writes by a title command, and a
    /// range of a host copy one writes and the other touches: the pairs the
    /// title's own fences are to order between its queues.
    textures: bool,
    ranges: bool,
    /// Both name a copy of memory the GPU owns or a buffer object (reads
    /// and writes not told apart).
    held: bool,
}

/// Whether submission `a` must go behind flight `b` of the other host
/// queue, by what both touch as the layer tracks it (the rule is the same
/// either way round):
/// - a texture both name, one of the two writing it, or taking it to a
///   copy layout and back for a copy back (a layout change of the layer's
///   own on one queue may not meet a use on the other). A layout change a
///   barrier of the title's states is no reason: it stands on the host
///   where it stands on the console, and the title orders it against its
///   other queue's uses by its fences as it does there;
/// - a range of a host copy one writes and the other reads or writes;
/// - a host copy one writes that the other's layer copies on the card,
///   compare in the card's memory or fills on the card read;
/// - a fill of one over a copy the other's compare reads;
/// - two compares in the card's memory, whatever copies they read: the
///   fetch behind a compare takes its tickets on the card in the order the
///   lists run, and the landings count on that being the line's order
///   ([`inflight_tickets_landed`]).
///
/// Copies of memory the GPU owns and buffer objects both name are not a
/// reason: in a list the layer neither copies into them nor moves them
/// (its sends to them go ahead of a submission's lists, ordered by
/// [`Host::graphics_send`] and the compute queue's wait for the sends), so
/// what both do there is the title's commands, ordered by its fences as on
/// the console. They are counted.
fn meet(a: &Touch, b: &Touch) -> Shared {
    let mut s = Shared::default();
    for (k, u) in &a.textures {
        let Some(v) = b.textures.get(k) else { continue };
        if u.write || v.write {
            s.order = true;
            s.textures = true;
        } else if u.bracket || v.bracket {
            s.order = true;
        }
    }
    'writes: for (x, y) in [(a, b), (b, a)] {
        for (k, w) in &x.writes {
            if y.reads.get(k).is_some_and(|r| ranges_meet(r, w)) || y.writes.get(k).is_some_and(|r| ranges_meet(r, w)) {
                s.order = true;
                s.ranges = true;
                // The other writes and fills can only set these same two flags.
                break 'writes;
            }
            if y.steps.get(k).is_some_and(|r| ranges_meet(r, w)) || y.card.contains(k) || y.fills.contains(k) {
                s.order = true;
            }
        }
        if x.fills.iter().any(|k| y.card.contains(k)) {
            s.order = true;
        }
    }
    if !a.card.is_empty() && !b.card.is_empty() {
        s.order = true;
    }
    // Order cross-queue ray-tracing structure/positions writes against any RT
    // read or write on the other queue (non-RT compute still overlaps freely;
    // larp #5507).
    if (a.rt_write && (b.rt_read || b.rt_write)) || (b.rt_write && a.rt_read) {
        s.order = true;
    }
    s.held = a.held.iter().any(|k| b.names(*k)) || b.held.iter().any(|k| a.names(*k));
    s
}

/// The textures of submission `t` that the layer takes to a copy layout
/// and back for a copy back and that its lists do not write, which a
/// flight of the other host queue may read through a view picked from a
/// heap (which no [`Touch`] holds): each asks the wait for every flight of
/// the other queue. A texture the submission writes by the title's
/// commands is not asked about: the title orders its writes against every
/// read on its other queues by its fences. Nor is a layout change a
/// barrier of the title's states ([`meet`]). `newest` is the newest flight
/// of the other queue the submission is not behind yet: one that names the
/// texture is behind every flight before it on its queue, and [`meet`]
/// puts the submission behind it.
fn untold(t: &Touch, newest: &Touch) -> u32 {
    t.textures.iter().filter(|(k, u)| u.bracket && !u.write && !newest.textures.contains_key(*k)).count() as u32
}

/// The other way round from [`untold`]: the textures flight `f` of the
/// other host queue takes to a copy layout and back for a copy back that
/// submission `t`, sent after it, does not name, which `t`'s lists may
/// reach through a view picked from a heap: each asks the wait for all of
/// `f`. The copy back follows `f`'s last list, behind every mark of `f`'s
/// (the signals behind its groups, [`Host::send_groups`]), so a value wait
/// of the title's met at a mark of `f`'s puts `t` behind `f`'s lists up to
/// it and not behind the copy back. A texture `f` writes by the title's
/// commands is asked about only where the title's waits put `t` behind a
/// mark of `f`'s (`floor`, the fence value of `f`'s queue they put it
/// behind, [`Host::title_ordered`], above `f`'s `from`): the title orders a
/// use of it on its other queues behind the write by its fences, and a use
/// behind none of `f` would meet the write on the console. One `f` does
/// not write (a first copy into a buffer just asked for) is asked about
/// whatever the title's waits. A texture `t` names is [`meet`]'s.
fn bracketed(t: &Touch, f: &Touch, floor: u64) -> u32 {
    let into = floor > f.from;
    f.textures.iter().filter(|(k, u)| u.bracket && (into || !u.write) && !t.textures.contains_key(*k)).count() as u32
}

/// [`Host::graphics_lists`] and [`Host::compute_lists`]: submission `t` to
/// host queue `queue` against `flights` of the other queue, those above
/// the title's order (oldest first; `waited`: the other queue's fence value
/// `queue` was told to wait for so far; `floor`: the one the title's waits
/// put `t` behind, [`Host::title_ordered`]). The newest flight it shares
/// something with ([`meet`]; 0: none), and where [`untold`] found textures
/// the newest flight does not name or [`bracketed`] textures of a flight
/// `queue` is not behind yet, the newest such flight with what each found.
/// The pairs the title's waits leave unordered are counted.
fn across(
    queue: usize,
    t: &Touch,
    flights: &[(u64, Option<&Touch>)],
    waited: u64,
    floor: u64,
) -> (u64, Option<(u64, [u32; 2])>) {
    let mut shared = 0;
    let mut pairs = [0u64; 3];
    let (mut latest, mut found) = (0, [0u32; 2]);
    for &(fence, other) in flights {
        let Some(other) = other else {
            shared = fence;
            continue;
        };
        let s = meet(t, other);
        if s.order {
            shared = fence;
        }
        for (n, on) in pairs.iter_mut().zip([s.textures, s.ranges, s.held]) {
            *n += u64::from(on);
        }
        if fence > waited {
            let n = bracketed(t, other, floor);
            if n > 0 {
                latest = fence;
                found[1] += n;
            }
        }
    }
    crate::queues::unordered(queue, pairs);
    if let Some(&(fence, Some(newest))) = flights.last()
        && fence > waited
    {
        let n = untold(t, newest);
        if n > 0 {
            latest = fence;
            found[0] = n;
        }
    }
    (shared, (latest > 0).then_some((latest, found)))
}

/// Whether two sorted, joined range lists of one host copy overlap.
fn ranges_meet(mut a: &[(usize, usize)], mut b: &[(usize, usize)]) -> bool {
    // The first range ends at or before the other list's start. Advance
    // one range for interleaved lists, or skip a longer run in one search.
    fn advance(ranges: &[(usize, usize)], start: usize) -> &[(usize, usize)] {
        let rest = &ranges[1..];
        if rest.first().is_some_and(|r| r.1 <= start) {
            &rest[rest.partition_point(|r| r.1 <= start)..]
        } else {
            rest
        }
    }

    while let (Some(&(start, end)), Some(&(from, to))) = (a.first(), b.first()) {
        if from >= to {
            b = &b[1..];
        } else if end <= from {
            a = advance(a, from);
        } else if to <= start {
            b = advance(b, start);
        } else {
            return true;
        }
    }
    false
}

/// One thing in the line of what waits for the card, in order. (A few
/// dozen in the line at most: the flights' size is not worth a box.)
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what,
    /// bytes, and the value of the flight's host queue fence from which the
    /// card has run everything before the write ([`Sent`]'s `writes`).
    Write(usize, crate::queue::Written, usize, u64),
    /// A fence signalled behind the flights before it, with a reference of
    /// its own: the title may release its last one before they land (#3033).
    Signal(crate::fence::FenceRef, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and read-backs may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// `written` by owner (`Shadow` pointer, or `0` for read-backs), joined
    /// per owner so an aliased `Shadow` refresh sees writes of other copies.
    by_copy: Vec<(usize, usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of landed flights, with when they landed: reset and given
    /// back by the lander ([`lander`]), on no thread a settle or the frame
    /// waits for. Only the relay adds to it, once the card has run them.
    landed: Vec<(std::time::Instant, Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`late`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
}

// Bottom-of-pipe writes still in flight or being landed (labels, fence
// values: `Late::Write`) do not hold back a submission whose CPU-side
// reads touch them: 18-34 such writes are in the air each frame, and if
// one sits inside a range refreshed every submission (the frame heap,
// say) nearly every submission would wait; where they lie has not been
// looked at in a run.

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    by_copy: Vec::new(),
    lists: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
const WHY_SYNC: usize = 2;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..; 3, 9 and 11 unused);
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, another host copy).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Diagnostics, since the last frame-rate line: the settles for title
/// memory read with the relay: settles, flights in the air
/// when each began, flights still in the air when each ended, microseconds
/// waited, microseconds of the relay's waits for fetches of card copies'
/// pieces that ended meanwhile, settles that left nothing in the air (the
/// card had nothing of ours queued when the submission went on preparing).
/// Then the settles made for the sweep ([`SWEEP_SETTLE_MS`]) and their
/// microseconds. Then, of the settling submissions' steps, those before
/// the first that the flights block (which could be done while waiting),
/// and all of them.
#[cfg(feature = "diagnostics")]
static READ_SETTLES: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Diagnostics, since the last frame-rate line: the first step of a
/// settling submission that the flights block, by kind: a fill of upload
/// memory whose bytes only one host copy's shaders may write (so a copy on
/// the card, behind the flights, would read them as the fill does after
/// the settle), another fill, a title buffer copy, a read of ours, a
/// refresh of a copy over bytes another copy's shaders write, a step of
/// ours that may write title memory; then the bytes that step reads, and
/// the bytes of the declared shader writes it meets.
#[cfg(feature = "diagnostics")]
static READ_FIRST: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Diagnostics: [`READ_FIRST`] for `step`, the first that the flights
/// block.
#[cfg(feature = "diagnostics")]
fn read_first(step: &Step, written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let (kind, from, len) = match step {
        &Step::Fill(_, src, len, _) => {
            let only = crate::shadow::find(src as u64, len as u64).is_some_and(|c| {
                let owner = std::sync::Arc::as_ptr(&c) as usize;
                by_copy.iter().filter(|&&(_, a, b)| a < src + len && src < b).all(|&(o, _, _)| o == owner)
            });
            (if only { 0 } else { 1 }, src, len)
        }
        &Step::Copy(_, src, len, _) => (2, src, len),
        &Step::HostRead(src, len, _) => (3, src, len),
        &Step::Refresh(_, at, len, _) => (4, at, len),
        &Step::Exact(_, at, len, _) => (4, at, len),
        _ => (5, 0, 0),
    };
    READ_FIRST[kind].fetch_add(1, Ordering::Relaxed);
    READ_FIRST[6].fetch_add(len as u64, Ordering::Relaxed);
    let met: usize = written.iter().filter(|r| r.0 < from + len && from < r.1).map(|r| r.1 - r.0).sum();
    READ_FIRST[7].fetch_add(met as u64, Ordering::Relaxed);
}

/// Diagnostics: a settle for title memory read under way ([`READ_SETTLES`]).
#[cfg(feature = "diagnostics")]
struct ReadSettle {
    started: std::time::Instant,
    fetching: u64,
}

#[cfg(feature = "diagnostics")]
impl ReadSettle {
    fn flying() -> u64 {
        line().line.iter().filter(|l| matches!(l, Late::Run(_))).count() as u64
    }

    fn begin(runs: &[&HostList]) -> Self {
        READ_SETTLES[1].fetch_add(Self::flying(), Ordering::Relaxed);
        let (written, by_copy) = {
            let line = line();
            (line.written.clone(), line.by_copy.clone())
        };
        let (mut before, mut total) = (None, 0u64);
        for list in runs {
            for step in &list.deferred().copies {
                if before.is_none()
                    && let Some(item) = CardStep::of(0, 0, step)
                    && blocked_by(&written, &by_copy, &[item], false).is_some()
                {
                    before = Some(total);
                    read_first(step, &written, &by_copy);
                }
                total += 1;
            }
        }
        READ_SETTLES[8].fetch_add(before.unwrap_or(total), Ordering::Relaxed);
        READ_SETTLES[9].fetch_add(total, Ordering::Relaxed);
        ReadSettle {
            started: std::time::Instant::now(),
            fetching: RELAY_STATS[3].load(Ordering::Relaxed),
        }
    }

    fn end(self) {
        let left = Self::flying();
        READ_SETTLES[0].fetch_add(1, Ordering::Relaxed);
        READ_SETTLES[2].fetch_add(left, Ordering::Relaxed);
        READ_SETTLES[3].fetch_add(self.started.elapsed().as_micros() as u64, Ordering::Relaxed);
        READ_SETTLES[4].fetch_add(RELAY_STATS[3].load(Ordering::Relaxed).saturating_sub(self.fetching), Ordering::Relaxed);
        READ_SETTLES[5].fetch_add(u64::from(left == 0), Ordering::Relaxed);
    }
}

/// With the present sent ahead ([`late`]): at least this many
/// milliseconds between the settles made so that the sweep finds nothing
/// in the air. Each settles every flight, with the card's work and the
/// copy-back still to wait for: one run (3.6 frames a second) made 0.2 a
/// frame, 15 ms a frame of waiting. A longer time keeps idle host objects
/// (copies of windows) that long before they are let go.
const SWEEP_SETTLE_MS: u64 = 5000;

/// What the flights in the air may write ([`Line`]'s `written` and
/// `by_copy`) as they were last changed, written under the line's lock
/// ([`in_air_changed`]): the recording threads ask at every constant view,
/// and do not wait for the line or for each other.
#[allow(clippy::type_complexity)]
static IN_AIR: std::sync::RwLock<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)> =
    std::sync::RwLock::new((Vec::new(), Vec::new()));

/// Lock-free seqlock bounding box over `IN_AIR` (`[min, max)` covering every
/// range in `written` and `by_copy`; `min >= max` when empty). Recording
/// threads test disjointness with pure read-only loads instead of contending
/// on `IN_AIR`'s `RwLock` atomic counter across cores; concurrent updates fall
/// back cleanly to `IN_AIR.read()`.
static IN_AIR_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static IN_AIR_MIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
static IN_AIR_MAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn in_air_disjoint(from: usize, to: usize) -> bool {
    let s1 = IN_AIR_SEQ.load(Ordering::Acquire);
    if s1 & 1 != 0 {
        return false;
    }
    let min = IN_AIR_MIN.load(Ordering::Acquire);
    let max = IN_AIR_MAX.load(Ordering::Acquire);
    // Pairs with `fence(Release)` after the writer's odd `IN_AIR_SEQ` store so
    // the bounds loads cannot sink past the sequence re-check on weak models.
    std::sync::atomic::fence(Ordering::Acquire);
    if IN_AIR_SEQ.load(Ordering::Acquire) != s1 {
        return false;
    }
    min >= max || to <= min || from >= max
}

/// The line's `written` and `by_copy` are these now.
fn in_air_changed(written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let mut now = IN_AIR.write().unwrap_or_else(|e| e.into_inner());
    let mut min = usize::MAX;
    let mut max = 0usize;
    for &(a, b) in written {
        if a < b {
            min = min.min(a);
            max = max.max(b);
        }
    }
    for &(_, a, b) in by_copy {
        if a < b {
            min = min.min(a);
            max = max.max(b);
        }
    }
    let seq = IN_AIR_SEQ.load(Ordering::Relaxed);
    IN_AIR_SEQ.store(seq.wrapping_add(1), Ordering::Relaxed);
    std::sync::atomic::fence(Ordering::Release);
    now.0.clear();
    now.0.extend_from_slice(written);
    now.1.clear();
    now.1.extend_from_slice(by_copy);
    IN_AIR_MIN.store(min, Ordering::Relaxed);
    IN_AIR_MAX.store(max, Ordering::Relaxed);
    IN_AIR_SEQ.store(seq.wrapping_add(2), Ordering::Release);
}

/// Whether title memory `[from, to)` lies in what flights in the air may
/// write (with [`late`]).
pub(crate) fn flights_write(from: usize, to: usize) -> bool {
    if in_air_disjoint(from, to) {
        return false;
    }
    touches(&IN_AIR.read().unwrap_or_else(|e| e.into_inner()).0, from, to)
}

/// Whether what flights in the air may write of title memory `[from, to)`
/// is all written through the host copy `copy` (its shaders write that
/// copy's buffer; a texture read-back, or another copy over the same bytes,
/// lands in title memory only, so `copy`'s card side would not hold it).
pub(crate) fn flights_write_only(copy: &crate::shadow::Shadow, from: usize, to: usize) -> bool {
    if in_air_disjoint(from, to) {
        return true;
    }
    let owner = copy as *const crate::shadow::Shadow as usize;
    let now = IN_AIR.read().unwrap_or_else(|e| e.into_inner());
    now.1
        .iter()
        .filter(|&&(_, a, b)| a < to && from < b)
        .all(|&(o, _, _)| o == owner)
}

/// Whether a fill of upload memory (`Step::Fill`: a table's or a root
/// constant buffer view in the list's scratch memory) that reads bytes a
/// flight's shaders write is done on the card instead of settling the
/// submission (with the relay's exact mode).
///
/// When the submission is planned ([`plan_card_order`]): if only one host
/// copy's shaders write those bytes, no bottom-of-pipe write lands in them,
/// the list's scratch is in a GPU upload heap, and no list of the
/// submission before this one declares a write of those bytes, then at its
/// turn the copy's range is refreshed (around what the shaders write) and
/// the card copies the bytes from the copy's buffer into the scratch in the
/// list's prelude, behind the flights (on the same host queue by its
/// order, on the other by a wait, [`meet`]), as
/// [`HostList::card_constants`] does for what it sees at recording. A fill where that cannot be done
/// (or whose copy the title wrote under the flights' writes, found after
/// the submission's write-watch asking: [`recheck_plan`]) is done on the
/// CPU at its turn as before, the flights it meets waited for just before
/// its list's steps: the lists before it are prepared meanwhile, and by
/// then those flights have often landed. (The first form of the switch
/// waited at the fill itself, with its list's steps held, which a landing
/// that needs the same list's steps could not get past.)
///
/// Two runs: 2.0 and 1.0 settles for title memory read a frame began at
/// such a fill. A third (with the first form of the switch, which waited at
/// the fill itself where it could not copy on the card): the fill settles
/// were gone, and the fills' line counted none met at their turn: the
/// only way that line counts nothing is that by then the flights they met
/// at the start of the submission had landed, so the fills were done on
/// the CPU, after the landing, with the right bytes.
/// The line now also counts the fills that met flights' writes when their
/// submission began.
pub(crate) fn fill_late() -> bool {
    late()
}

/// Since the last frame-rate line, with [`fill_late`]: fills done on the
/// card, waits before a list for its fills' flights and their time
/// (microseconds), fills that met a flight's writes when their submission
/// began; the bytes the card copied, and the preludes that did.
static FILL_LATE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Since the last frame-rate line: tables' constant views in the fed
/// graphics heap read where they are, in the heap view
/// (`crate::draw`'s `table_constants`).
pub(crate) static CONSTANTS_IN_PLACE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Constant views whose bytes are in a buffer on the card
/// (`crate::draw` `table_constants`, `root_view`). Tables' views of what
/// flights write: bound where they are, copied for not lying on 256 bytes,
/// copied for the view's room; the same three of memory the GPU owns; root
/// views of memory the GPU owns not on 256 bytes, copied; of the tables'
/// views not on 256 bytes, those whose title address is on 256 bytes and
/// those inside a piece (`crate::pieces`); of the latter, those filled on
/// the CPU from the piece's system copy (`crate::draw` `piece_constants`;
/// not copied, so in neither count of copies), and those still copied on
/// the card: of a piece a program was declared to write, with no scratch
/// memory.
pub(crate) static CARD_CONSTANTS: [std::sync::atomic::AtomicU64; 12] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// Whether a title buffer copy (`Step::Copy`) whose source bytes a
/// flight's shaders write is done on the card in queue order instead of
/// settling the submission (with the relay's exact mode).
///
/// At submission, if the flights' writes the copy's source meets are all
/// one host copy's (the source's own), the destination is a host copy too,
/// no flight writes the destination, and no other step of the submission
/// reads or writes the destination's bytes in title memory (or through
/// another copy): the source copy's range is brought up to date (around
/// what the flights' shaders write, as any refresh), the destination
/// copy's range too, and that range is declared written by this
/// submission, as a shader's write is. In the list's prelude the card then
/// copies the bytes from the source copy into the destination copy, behind
/// the flights (on the same host queue by its order, on the other by a
/// wait, [`meet`]). Title memory at the destination is not
/// written now: the flight's landing puts the bytes there, as for any
/// shader write, before anything that tells the title its work is done.
///
/// What could read the destination's stale title bytes meanwhile: our
/// refreshes of that copy (they leave declared ranges alone), of other
/// copies over those bytes and other steps reading them (they meet this
/// flight's declared write and wait for it, as for any shader write); the
/// title's CPU (the copy is GPU work: only after the fence, which waits for
/// the landing). Anything else keeps the old way: the submission settles
/// before its steps.
///
/// One run: 1.0 settle a frame began at such a copy (0.34 MB read on
/// average), each draining all flights in the air.
pub(crate) fn copy_late() -> bool {
    late()
}

/// Whether a refresh of a host copy over bytes another copy's shaders
/// write in a flight (`Step::Refresh`, the settle "a refresh of a copy over
/// bytes another copy's shaders write") is done without settling
/// (with the relay's exact mode).
///
/// The bytes the other copy's shaders write are closed to this copy's
/// refreshes ([`Closed`]: declared as this submission's, with nothing put
/// back from them when it lands), the refresh is done around them, and
/// ahead of the submission's lists the card copies them from that copy into
/// this one, behind the flights (on the same host queue by its order, on
/// the other by a wait, [`meet`]): on the card this copy
/// holds what the flight wrote, as it would after a settle. Where each such
/// byte is written by one other copy's flights and by none of this copy's
/// (in the air or in this submission), in any host copy but one in title
/// memory itself: one in the card's memory (its CPU side keeps what it had
/// there) or a window the card reads where the CPU writes it (in the PC's
/// memory, or mapped from the card's: in one run every such refresh was of a
/// 4 MiB window over 8-64-byte writes of other copies).
///
/// Exact: the copy's bytes there are the writing flight's, as after the
/// settle. Until this submission lands they stay closed, so no refresh puts
/// title memory's older bytes over them while its lists may read them, and
/// later submissions find them as the other copy's writes in the air (a
/// refresh of this copy over them is planned the same way again, or
/// settles; title memory read there waits for this flight). Nothing is put
/// back into title memory from them: the other copy's own flight landed
/// first and put the same bytes there, and a write of the title's CPU
/// there after that flight's fence is not overwritten. When this flight
/// lands the bytes open, title memory having changed there since the copy
/// took it, and the next refresh takes them.
///
/// Not chosen: refreshing around those bytes with no card copy, letting the
/// landing bring them. This submission's lists would read the copy's old
/// bytes there, not the flight's: inexact wherever they read them.
///
/// One run: 0.8 settle a frame began at such a refresh; another: 1.2, none taken
/// to the card while only copies in the card's memory were.
pub(crate) fn refresh_late() -> bool {
    late()
}

/// A copy between host copies on the card, ahead of a submission's lists:
/// from `src`'s buffer at `from` into `dst`'s at `to`, `len` bytes. Ahead
/// of all the lists, as the title buffer copies done on the CPU and the
/// refreshes are (their bytes go up before the lists).
struct CardCopy {
    src: std::sync::Arc<crate::shadow::Shadow>,
    from: u64,
    dst: std::sync::Arc<crate::shadow::Shadow>,
    to: u64,
    len: u64,
}

/// What a submission does on the card for a step instead of settling
/// ([`copy_late`], [`refresh_late`]), by the step's address.
enum Planned {
    /// A title buffer copy: from this copy into that one; its source
    /// (address, bytes); and other copies that hold destination bytes the
    /// submission refreshes, with the destination bytes each holds
    /// (address, end), copied into from the source too.
    Copy(
        std::sync::Arc<crate::shadow::Shadow>,
        std::sync::Arc<crate::shadow::Shadow>,
        usize,
        usize,
        Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    ),
    /// A refresh: these ranges (address, end) from these copies after it.
    Refresh(Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>),
    /// A fill of upload memory ([`fill_late`]): from this copy (at this
    /// offset) into this scratch chunk (at that offset); its list in the
    /// submission and the title bytes it reads (from, to).
    Fill(std::sync::Arc<crate::shadow::Shadow>, ID3D12Resource, u64, u64, usize, usize, usize),
    /// A fill of upload memory ([`fill_late`]) that is done on the CPU as
    /// before, once the flights that write `[from, to)` have landed: they
    /// are waited for before the steps of its list (the list's index in
    /// the submission, from, to), not before the submission's.
    Wait(usize, usize, usize),
}

thread_local! {
    /// The submitting thread's plan for the submission it prepares.
    static PLANNED: std::cell::RefCell<FastMap<usize, Planned>> = std::cell::RefCell::new(FastMap::default());
}

/// Since the last frame-rate line: title buffer copies done on the card
/// ([`copy_late`]), and their bytes; such copies left to the settle;
/// refreshes followed by card copies ([`refresh_late`]), and the bytes;
/// such refreshes left to the settle; steps taken off the plan after the
/// asking ([`recheck_plan`]), and the waits that made (microseconds); card
/// copies of a title buffer copy's bytes into other copies over its
/// destination; refreshes so followed of copies not in the card's memory.
static CARD_ORDER: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Since the last frame-rate line, [`recheck_plan`]: steps taken off the
/// plan by kind (a title buffer copy, a refresh, a fill) and why their
/// source counted as written under the flights' writes (`Shadow::stale_why`:
/// the memory not write-watched, the asking not covering it, a page of it
/// written since the copy took it), at `kind * 3 + why`.
static RECHECK: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// Clones the host copy named by step `step_idx` of `runs[list]`, only when
/// [`plan_card_order`] actually adds a card-planned copy or refresh for it.
fn clone_step_shadow(runs: &[&HostList], list: usize, step_idx: usize) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    let deferred = runs.get(list)?.deferred();
    match deferred.copies.get(step_idx)? {
        Step::Refresh(shadow, ..) | Step::Exact(shadow, ..) | Step::GpuWrite(shadow, ..) => Some(shadow.clone()),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CardKind {
    Copy,
    Fill,
    Refresh,
    Read, // HostRead or Exact, neither of which can be planned.
    GpuWrite,
    Run,
}

/// Compact view of a recorded step, shared by the card planner and every
/// flight check. The address identifies a plan entry, never a borrowed Step.
#[derive(Clone, Copy, Debug)]
struct CardStep {
    list: usize,
    step_idx: usize,
    at: usize,
    kind: CardKind,
    from: usize,
    to: usize,
    src: usize,
    shadow_ptr: usize,
}

impl CardStep {
    fn of(list: usize, step_idx: usize, step: &Step) -> Option<Self> {
        use std::sync::Arc;
        let item = |kind, from, len, src, shadow_ptr| Self {
            list, step_idx, at: step as *const Step as usize, kind, from, to: from + len, src, shadow_ptr,
        };
        Some(match step {
            &Step::Copy(dst, src, len, _) => item(CardKind::Copy, dst, len, src, 0),
            &Step::Fill(dst, src, len, _) => item(CardKind::Fill, src, len, dst, 0),
            Step::Refresh(shadow, address, len, _) => item(CardKind::Refresh, *address, *len, 0, Arc::as_ptr(shadow) as usize),
            Step::Exact(shadow, address, len, _) => item(CardKind::Read, *address, *len, 0, Arc::as_ptr(shadow) as usize),
            &Step::HostRead(src, len, _) => item(CardKind::Read, src, len, 0, 0),
            Step::GpuWrite(shadow, address, len) => item(CardKind::GpuWrite, *address, *len, 0, Arc::as_ptr(shadow) as usize),
            Step::Run(_) => item(CardKind::Run, 0, 0, 0, 0),
            Step::Host(_) => return None,
        })
    }
}

/// The write-watch asking covers plain refreshes and planned sources.
/// The stale check covers plain and exact refreshes only, in first-seen
/// order because all copies share a finite merge budget.
struct RefreshSpan {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    ask: (usize, usize),
    stale: (usize, usize),
}

#[derive(Default)]
struct SubmitCopies {
    items: Vec<CardStep>,
    has_run: bool,
    // (list, from, to) for each shadow. Keep disjoint shader writes separate.
    gpu_writes: FastMap<usize, Vec<(usize, usize, usize)>>,
    written: Vec<(usize, usize)>,
    by_copy: Vec<(usize, usize, usize)>,
    spans: Vec<RefreshSpan>,
    by_shadow: FastMap<usize, usize>,
    // (list occurrence, step index), retaining repeated lists and the
    // insertion point of each list's dynamically generated card writes.
    writes: Vec<(usize, usize)>,
}

impl SubmitCopies {
    fn span(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> &mut RefreshSpan {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let index = self.by_shadow.entry(key).or_insert_with(|| {
            self.spans.push(RefreshSpan {
                shadow: shadow.clone(),
                ask: (usize::MAX, 0),
                stale: (usize::MAX, 0),
            });
            self.spans.len() - 1
        });
        &mut self.spans[*index]
    }

    fn gather(&mut self, list: usize, steps: &[Step]) {
        let checking = !self.written.is_empty();
        for (i, step) in steps.iter().enumerate() {
            if checking && let Some(item) = CardStep::of(list, i, step) {
                match item.kind {
                    CardKind::Run => self.has_run = true,
                    CardKind::GpuWrite => {
                        self.gpu_writes.entry(item.shadow_ptr).or_default().push((list, item.from, item.to));
                    }
                    _ => {}
                }
                self.items.push(item);
            }
            match step {
                Step::Refresh(shadow, a, len, _) | Step::Exact(shadow, a, len, _) => {
                    let span = self.span(shadow);
                    let b = *a + *len;
                    span.stale = (span.stale.0.min(*a), span.stale.1.max(b));
                    if matches!(step, Step::Refresh(..)) {
                        span.ask = (span.ask.0.min(*a), span.ask.1.max(b));
                    }
                }
                Step::GpuWrite(..) => self.writes.push((list, i)),
                _ => {}
            }
        }
    }

    fn reset(&mut self) {
        self.items.clear();
        self.has_run = false;
        self.gpu_writes.reuse();
        self.written.clear();
        self.by_copy.clear();
        self.spans.clear();
        self.by_shadow.reuse();
        self.writes.clear();
    }

    fn snapshot(&mut self, line: &Line) {
        self.written.clone_from(&line.written);
        self.by_copy.clone_from(&line.by_copy);
    }
}

/// Snapshot the flights once for planning and the initial block check.
/// Only the relay can change the line under the submission lock, by
/// landing writes. Wait predicates and post-watch checks use the live line.
fn prepare_copies(runs: &[&HostList], late: bool, copies: &mut SubmitCopies) {
    use std::sync::Arc;
    PLANNED.with(|p| p.borrow_mut().reuse());
    let planning = late && (copy_late() || refresh_late() || fill_late());
    let mut owners = FastMap::default();
    if late {
        let line = line();
        copies.snapshot(&line);
        if planning && !copies.written.is_empty() {
            for item in &line.line {
                if let Late::Run(flight) = item {
                    // Closed ranges count as the copy's they came from.
                    for shadow in flight.back.iter().map(|(s, _)| s).chain(flight.closed.iter().map(|(_, _, from)| from)) {
                        owners.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| shadow.clone());
                    }
                }
            }
        }
    }
    for (i, list) in runs.iter().enumerate() {
        copies.gather(i, &list.deferred().copies);
    }
    if planning && !copies.has_run && !copies.items.is_empty() {
        plan_card_order(runs, copies, &owners);
    }
}

/// Repeated lists share one step address and one upload destination. If
/// any occurrence needs the CPU, wait before the first one. Under the
/// submission lock the relay can only remove outstanding writes.
fn plan_cpu_fill(plan: &mut FastMap<usize, Planned>, step: &CardStep) {
    let entry = plan.entry(step.at).or_insert(Planned::Wait(step.list, step.from, step.to));
    if let Planned::Fill(.., first, from, to) = *entry {
        *entry = Planned::Wait(first, from, to);
    }
}

/// Which steps the card can do in queue order instead of settling the flights.
fn plan_card_order(
    runs: &[&HostList],
    copies: &SubmitCopies,
    owners: &FastMap<usize, std::sync::Arc<crate::shadow::Shadow>>,
) {
    let _zone = larp_tracy::zone!("plan_card_order");
    use std::sync::Arc;
    let SubmitCopies { items, written, by_copy, gpu_writes, .. } = copies;
    let card = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    let any_written = |from: usize, to: usize| touches(written, from, to);
    let shaders_write = |copy: usize, before_list: usize, from: usize, to: usize| {
        gpu_writes.get(&copy).is_some_and(|w| w.iter().any(|&(l, a, b)| l < before_list && a < to && from < b))
    };
    if fill_late() {
        let met = items.iter().filter(|t| t.kind == CardKind::Fill && any_written(t.from, t.to)).count();
        FILL_LATE[3].fetch_add(met as u64, Ordering::Relaxed);
    }
    let one_owner = |from: usize, to: usize| -> Option<usize> {
        let mut owners = by_copy.iter().filter(|&&(_, a, b)| a < to && from < b).map(|&(o, _, _)| o);
        let first = owners.next()?;
        owners.all(|o| o == first).then_some(first)
    };
    // (Not the fed heap: the layer puts no copy of its own into it.)
    let usable = |c: &crate::shadow::Shadow, from: usize, len: usize| {
        !c.writes_stay() && c.offset_in(from as u64).is_some() && c.left(from as u64) >= len as u64
    };
    let key = |c: &Arc<crate::shadow::Shadow>| Arc::as_ptr(c) as usize;
    let mut plan = PLANNED.take();
    // The buffers the card copies read and write: one list does them all,
    // and a buffer is not both (each stays in one state there).
    let mut reads: Vec<usize> = Vec::new();
    let mut writes: Vec<usize> = Vec::new();
    fn take(reads: &mut Vec<usize>, writes: &mut Vec<usize>, from: &[usize], to: usize) -> bool {
        if from.iter().any(|f| writes.contains(f) || *f == to) || reads.contains(&to) {
            return false;
        }
        reads.extend(from.iter().copied());
        writes.push(to);
        true
    }
    for (n, t) in items.iter().enumerate() {
        match t.kind {
            CardKind::Fill if fill_late() => {
                let (src, len, dst) = (t.from, t.to - t.from, t.src);
                if !any_written(src, src + len) {
                    continue;
                }
                if let Some(owner) = one_owner(src, src + len)
                    && let Some(shadow) = crate::shadow::find(src as u64, len as u64)
                    && key(&shadow) == owner
                    && usable(&shadow, src, len)
                    && let Some(from) = shadow.offset_in(src as u64)
                    && let Some((chunk, at)) = runs[t.list].fill_chunk(dst, len)
                    // The prelude runs after the submission's lists before
                    // this one: none of them may write the bytes (the fill
                    // on the CPU takes them as they were before all lists).
                    && !shaders_write(owner, t.list, src, src + len)
                {
                    // Preserve an earlier CPU wait or the first list index
                    // in case recheck_plan moves this fill back to the CPU.
                    plan.entry(t.at).or_insert(Planned::Fill(shadow, chunk, at, from, t.list, src, src + len));
                } else {
                    plan_cpu_fill(&mut plan, t);
                }
            }
            CardKind::Copy if copy_late() && card => {
                let (dst, src, len) = (t.from, t.src, t.to - t.from);
                if !any_written(src, src + len) && !any_written(dst, dst + len) {
                    continue;
                }
                let why: Result<Planned, &str> = (|| {
                    if touches(written, dst, dst + len) {
                        return Err("flights write its destination");
                    }
                    let source = crate::shadow::find(src as u64, len as u64).ok_or("no host copy of its source")?;
                    let dest = crate::shadow::find(dst as u64, len as u64).ok_or("no host copy of its destination")?;
                    if !usable(&source, src, len) || !usable(&dest, dst, len) || key(&source) == key(&dest) {
                        return Err("the fed heap's copy, too short, or the same copy");
                    }
                    if by_copy.iter().any(|&(o, a, b)| a < src + len && src < b && o != key(&source)) {
                        return Err("another copy's shaders write its source");
                    }
                    // The other steps over the destination's bytes. One before
                    // the copy that reads them reads title memory as it was
                    // before the copy, as on the CPU (title memory is not
                    // written now). A refresh after it of another copy that
                    // holds them gets them from the source on the card too
                    // (the copy on the CPU would have put them into title
                    // memory before that refresh read it); anything else
                    // after it that reads them, and anything that writes
                    // them, keeps the settle.
                    let mut extra: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
                    for (m, u) in items.iter().enumerate() {
                        if m == n {
                            continue;
                        }
                        if m > n && u.kind == CardKind::Copy && u.src < dst + len && dst < u.src + (u.to - u.from) {
                            return Err("another title buffer copy after it reads its destination");
                        }
                        if !(u.from < dst + len && dst < u.to) {
                            continue;
                        }
                        match (u.kind, u.shadow_ptr) {
                            (CardKind::Refresh | CardKind::GpuWrite, c_ptr) if c_ptr != 0 && c_ptr == key(&dest) => {}
                            // (Not a fill the plan may take to the card: that
                            // reads a copy's buffer after the card copies.)
                            (CardKind::Fill, _) if m < n && !(fill_late() && any_written(u.from, u.to)) => {}
                            (CardKind::Refresh | CardKind::Read, _) if m < n => {}
                            (CardKind::Refresh, c_ptr) if c_ptr != 0 => {
                                if c_ptr == key(&source) {
                                    return Err("its source's copy holds its destination's bytes");
                                }
                                if extra.iter().any(|e| key(&e.0) == c_ptr) {
                                    continue;
                                }
                                let Some(c) = clone_step_shadow(runs, u.list, u.step_idx) else {
                                    return Err("another step of the submission touches its destination");
                                };
                                // All the destination's bytes the copy holds.
                                let (start, n) = c.span();
                                let (a, b) = (dst.max(start as usize), (dst + len).min((start + n) as usize));
                                if a >= b || !usable(&c, a, b - a) {
                                    return Err("another copy over its destination is the fed heap's, or too short");
                                }
                                extra.push((c, a, b));
                            }
                            (CardKind::GpuWrite, _) => return Err("another copy's shaders write its destination in this submission"),
                            (CardKind::Copy, _) => return Err("another title buffer copy writes its destination"),
                            (CardKind::Fill, _) => return Err("a fill after it reads its destination"),
                            (CardKind::Read, _) => return Err("a texture, a read on the CPU or an exact refresh after it reads its destination"),
                            _ => return Err("another step of the submission touches its destination"),
                        }
                    }
                    // One list does the card copies: the source is read
                    // there, each destination written, none both.
                    let tos: Vec<usize> = std::iter::once(key(&dest)).chain(extra.iter().map(|e| key(&e.0))).collect();
                    if tos.iter().any(|&to| to == key(&source) || reads.contains(&to)) || writes.contains(&key(&source)) {
                        return Err("its copies meet another card copy of the list");
                    }
                    for &to in &tos {
                        take(&mut reads, &mut writes, &[key(&source)], to);
                    }
                    Ok(Planned::Copy(source, dest, src, len, extra))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_copy(runs[t.list], dst, src, len, by_copy, why.as_ref().err().copied());
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[2].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            CardKind::Refresh if refresh_late() && card => {
                if t.shadow_ptr == 0 {
                    continue;
                }
                let (from, to) = (t.from, t.to);
                let mine = t.shadow_ptr;
                if !touches_other(written, by_copy, mine, from, to) {
                    continue;
                }
                let Some(copy) = clone_step_shadow(runs, t.list, t.step_idx) else {
                    continue;
                };
                let why: Result<Planned, &str> = (|| {
                    // Any host copy: in the card's memory (the CPU's side
                    // stays as the refresh leaves it), or one the card reads
                    // where the CPU writes it (a window in the PC's memory or
                    // mapped from the card's): either way the bytes are
                    // closed to its refreshes until this flight lands, so the
                    // CPU writes nothing there that the card copy wrote.
                    let mut pieces = Vec::new();
                    let mut sources = Vec::new();
                    for &(o, a, b) in by_copy.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                        let (a, b) = (a.max(from), b.min(to));
                        if o == 0 {
                            return Err("a read-back writes those bytes");
                        }
                        if by_copy.iter().any(|&(p, c, d)| p != o && c < b && a < d) {
                            return Err("two copies' shaders write the same bytes");
                        }
                        let source = owners.get(&o).cloned().ok_or("the writing flight is being landed")?;
                        if !usable(&source, a, b - a) || !usable(&copy, a, b - a) {
                            return Err("the fed heap's copy, or too short");
                        }
                        if shaders_write(mine, usize::MAX, a, b) {
                            return Err("its own shaders write those bytes in this submission");
                        }
                        sources.push(o);
                        pieces.push((source, a, b));
                    }
                    if !take(&mut reads, &mut writes, &sources, mine) {
                        return Err("its copies meet another card copy of the list");
                    }
                    Ok(Planned::Refresh(pieces))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_refresh(&copy, from, to, by_copy, why.as_ref().err().copied());
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[5].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            _ => {}
        }
    }
    PLANNED.set(plan);
}

/// After the submission's write-watch asking: takes off the plan
/// ([`plan_card_order`]) each step whose source copy the title wrote under
/// the flights' declared writes since the copy took it
/// (`Shadow::stale_why`): on the card that copy holds older bytes
/// there than title memory where the flights' shaders write nothing, and
/// the card would copy those. A fill so taken off is done on the CPU once
/// its flights have landed (`Planned::Wait`); whether a copy or a refresh
/// was taken off (the submission may then be blocked).
fn recheck_plan() -> bool {
    // Whether the source piece `[a, a + n)` of `w` still holds bytes the
    // title changed after the copy took them (`kind`: 0 a copy, 1 a
    // refresh, 2 a fill; counted in `RECHECK`).
    let stale = |w: &crate::shadow::Shadow, a: usize, n: usize, kind: usize| -> bool {
        let Some(why) = w.stale_why(a, n) else {
            return false;
        };
        RECHECK[kind * 3 + why].fetch_add(1, Ordering::Relaxed);
        true
    };
    PLANNED.with(|p| {
        let mut p = p.borrow_mut();
        let before = p.len();
        let mut waits = Vec::new();
        p.retain(|at, planned| match planned {
            Planned::Copy(source, _, src, len, _) => !stale(source, *src, *len, 0),
            &mut Planned::Fill(ref shadow, _, _, _, list, from, to) => {
                if stale(shadow, from, to - from, 2) {
                    // On the CPU after all, once its flights have landed.
                    waits.push((*at, Planned::Wait(list, from, to)));
                    return false;
                }
                true
            }
            // Each piece looked at (and counted), not only up to the first
            // stale one.
            Planned::Refresh(pieces) => !pieces.iter().fold(false, |any, (w, a, b)| stale(w, *a, b - a, 1) || any),
            Planned::Wait(..) => true,
        });
        let dropped = before - p.len();
        CARD_ORDER[6].fetch_add(dropped as u64, Ordering::Relaxed);
        p.extend(waits);
        before > p.len()
    })
}

/// Diagnostics: a title buffer copy whose bytes flights write, said for
/// the first 24 (destination, source, bytes): the copies on both sides,
/// whose writes it meets, the pipelines its list binds, and why it is not
/// done on the card if it is not.
#[cfg(feature = "diagnostics")]
fn say_blocked_copy(list: &HostList, dst: usize, src: usize, len: usize, by_copy: &[(usize, usize, usize)], why: Option<&str>) {
    static SAID: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() >= 24 || said.contains(&(dst, src, len)) {
            return;
        }
        said.push((dst, src, len));
    }
    let span = |at: usize| crate::shadow::find(at as u64, len as u64).map(|c| {
        let (a, n) = c.span();
        format!("{a:#x}+{n:#x}{}", if c.carded() { " on the card" } else { "" })
    });
    let met: Vec<String> = by_copy
        .iter()
        .filter(|&&(_, a, b)| a < src + len && src < b || a < dst + len && dst < b)
        .map(|&(o, a, b)| format!("{a:#x}..{b:#x} by {o:#x}"))
        .collect();
    let pipelines: Vec<String> = list
        .pipelines
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .take(4)
        .map(|s| s.to_string())
        .collect();
    tracing::debug!(
        dst = format_args!("{dst:#x}"),
        src = format_args!("{src:#x}"),
        len,
        source = ?span(src),
        destination = ?span(dst),
        met = ?met,
        pipelines = ?pipelines,
        on_card = why.is_none(),
        why_not = why.unwrap_or(""),
        "settles: a title buffer copy reads or writes bytes flights' shaders write (the first 24)"
    );
}

/// Diagnostics: as [`say_blocked_copy`], for a refresh over bytes another
/// copy's shaders write (the first 24 copies and ranges).
#[cfg(feature = "diagnostics")]
fn say_blocked_refresh(copy: &crate::shadow::Shadow, from: usize, to: usize, by_copy: &[(usize, usize, usize)], why: Option<&str>) {
    static SAID: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());
    let (start, n) = copy.span();
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() >= 24 || said.contains(&(start, from, to)) {
            return;
        }
        said.push((start, from, to));
    }
    let met: Vec<String> = by_copy
        .iter()
        .filter(|&&(_, a, b)| a < to && from < b)
        .map(|&(o, a, b)| format!("{a:#x}..{b:#x} by {o:#x}"))
        .collect();
    tracing::debug!(
        copy = format_args!("{start:#x}+{n:#x}{}", if copy.carded() { " on the card" } else { "" }),
        id = format_args!("{:#x}", copy as *const _ as usize),
        range = format_args!("{from:#x}..{to:#x}"),
        met = ?met,
        on_card = why.is_none(),
        why_not = why.unwrap_or(""),
        "settles: a refresh meets bytes another copy's shaders write (the first 24)"
    );
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// Whether `[from, to)` of `copy` overlaps an in-flight write belonging to
/// another host copy or to a read-back (`owner == 0`).
fn touches_other(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    copy: usize,
    from: usize,
    to: usize,
) -> bool {
    touches(written, from, to)
        && by_copy
            .iter()
            .any(|&(owner, a, b)| owner != copy && a < to && b > from)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    ranges.dedup_by(|next, prev| {
        if next.0 > prev.1 {
            return false;
        }
        prev.1 = prev.1.max(next.1);
        true
    });
}

/// `(owner, from, to)` ranges joined per `owner` where they overlap or touch.
fn join_copy_ranges(
    ranges: &mut Vec<(usize, usize, usize)>,
    more: impl IntoIterator<Item = (usize, usize, usize)>,
) {
    ranges.extend(more.into_iter().filter(|r| r.1 < r.2));
    ranges.sort_unstable();
    let mut kept = 0;
    for i in 0..ranges.len() {
        let (owner, from, to) = ranges[i];
        if kept != 0 && ranges[kept - 1].0 == owner && from <= ranges[kept - 1].2 {
            ranges[kept - 1].2 = ranges[kept - 1].2.max(to);
        } else {
            ranges[kept] = (owner, from, to);
            kept += 1;
        }
    }
    ranges.truncate(kept);
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// A run may touch any title memory, so it outranks even an earlier
/// blocking read. Otherwise preserve the first read's diagnostic category.
fn blocked_by_steps(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    items: &[CardStep],
    planned: &FastMap<usize, Planned>,
) -> Option<(usize, Option<usize>)> {
    if written.is_empty() {
        return None;
    }
    let mut read = None;
    for t in items {
        if t.kind == CardKind::Run {
            return Some((WHY_RUN, None));
        }
        if read.is_some() {
            continue;
        }
        let on_card = || !planned.is_empty() && planned.contains_key(&t.at);
        let overlaps = || touches(written, t.from, t.to);
        read = match t.kind {
            CardKind::Copy if !on_card() && (touches(written, t.src, t.src + (t.to - t.from)) || overlaps()) => Some(15),
            CardKind::Fill if !on_card() && overlaps() => Some(16),
            CardKind::Read if t.shadow_ptr == 0 => overlaps().then_some(16),
            CardKind::Read | CardKind::Refresh if (t.kind == CardKind::Read || !on_card())
                && touches_other(written, by_copy, t.shadow_ptr, t.from, t.to) => Some(17),
            _ => None,
        };
    }
    read.map(|stat| (WHY_READ, Some(stat)))
}

fn blocked_by(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    items: &[CardStep],
    count: bool,
) -> Option<usize> {
    let (why, stat) = PLANNED.with(|p| blocked_by_steps(written, by_copy, items, &p.borrow()))?;
    if count && let Some(slot) = stat {
        LATE_STATS[slot].fetch_add(1, Ordering::Relaxed);
    }
    Some(why)
}

fn late_blocked(copies: &SubmitCopies) -> Option<usize> {
    let _zone = larp_tracy::zone!("late_blocked");
    blocked_by(&copies.written, &copies.by_copy, &copies.items, true)
}

/// Pending writes can land between planning and the write-watch asking.
/// Check them here, after any wait, using the original merge budget.
fn stale_under_flights(spans: &[RefreshSpan]) -> bool {
    let mut runs_left = 512;
    spans.iter().any(|span| {
        let (from, to) = span.stale;
        from <= to && span.shadow.writes_pending() && span.shadow.merge_under_writes(from, to - from, &mut runs_left)
    })
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled (the line holds
/// a reference to `fence` until then). Whether it did; if not the caller
/// sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(
        crate::fence::FenceRef::retain(fence as crate::object::This),
        value,
    ));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind the
/// write's mark (the fence signal behind the list that holds the write,
/// [`Sent`]'s `writes`), which is the order the wait asks for; on the
/// flight's own host queue that is the queue's order, on the other a wait
/// for that value of the flight's queue's fence. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again. If it is met: per
/// host queue (`crate::queues`) the fence value it waits behind (0: none).
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return None;
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed, which
        // the card has run.)
        // A write of a flight in the air counts from its own mark: the value
        // of the flight's host queue fence signalled behind the list that
        // holds it, which is the flight's own fence unless that list ends
        // at the write.
        let mut flight = None;
        let writes = line.in_hand.iter().map(|(at, what, n)| (None, at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Run(f) => {
                flight = Some((f.queue, f.fence));
                None
            }
            Late::Write(at, what, n, mark) => Some((flight.map(|(q, f)| (q, f, *mark)), at, what, n)),
            Late::Signal(..) => None,
        }));
        for (by, at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        let mut after = [0; 2];
                        if let Some((queue, fence, mark)) = by {
                            after[queue] = if mark == 0 { fence } else { mark.min(fence) };
                            crate::queues::met_at(mark != 0 && mark < fence);
                        }
                        return Some(after);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return None;
        }
    }
    settle_now(WHY_VALUE);
    wait.met().then_some([0; 2])
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    // Until the device is published no caller can have submitted flights.
    // A CPU fence wait must not start (or block on) device initialization.
    let Some(host) = HOST.get().and_then(|h| h.as_ref().ok()) else {
        return;
    };
    let locking = crate::submitzones::within(crate::submitzones::Kind::Lock);
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    drop(locking);
    host.settle(&mut submitted, why);
}

/// [`settle_now`] for a fence the title blocks on.
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Since the last frame-rate line, with [`late`]: the most host lists
/// waiting in [`Line::landed`] at once, and the longest time in
/// microseconds from a flight's landing to the reset of its lists.
static LAND_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

type AvSetMmThreadCharacteristicsWFn =
    unsafe extern "system" fn(*const u16, *mut u32) -> *mut std::ffi::c_void;
type AvRevertMmThreadCharacteristicsFn =
    unsafe extern "system" fn(*mut std::ffi::c_void) -> i32;

struct AvrtFns {
    set: AvSetMmThreadCharacteristicsWFn,
    revert: AvRevertMmThreadCharacteristicsFn,
}

/// Dynamically resolves `avrt.dll` MMCSS entry points (`LoadLibraryW` +
/// `GetProcAddress`) so `avrt.dll` never becomes a static PE import.
fn avrt_fns() -> Option<&'static AvrtFns> {
    static FNS: OnceLock<Option<AvrtFns>> = OnceLock::new();
    FNS.get_or_init(|| {
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        use windows::core::s;
        // SAFETY: `avrt.dll` stays loaded for process lifetime; both symbol
        // signatures match Win32 MMCSS (`AvSetMmThreadCharacteristicsW` /
        // `AvRevertMmThreadCharacteristics`).
        unsafe {
            let module = LoadLibraryW(w!("avrt.dll")).ok()?;
            let set_sym = GetProcAddress(module, s!("AvSetMmThreadCharacteristicsW"))?;
            let revert_sym = GetProcAddress(module, s!("AvRevertMmThreadCharacteristics"))?;
            Some(AvrtFns {
                set: std::mem::transmute::<_, AvSetMmThreadCharacteristicsWFn>(set_sym),
                revert: std::mem::transmute::<_, AvRevertMmThreadCharacteristicsFn>(revert_sym),
            })
        }
    })
    .as_ref()
}

/// RAII guard reverting dynamic `"Games"` MMCSS thread registration on drop.
#[must_use]
struct MmcssGuard {
    task_handle: Option<*mut std::ffi::c_void>,
}

impl Drop for MmcssGuard {
    fn drop(&mut self) {
        if let (Some(handle), Some(fns)) = (self.task_handle.take(), avrt_fns()) {
            // SAFETY: `handle` came from `AvSetMmThreadCharacteristicsW` on this thread.
            unsafe {
                let _ = (fns.revert)(handle);
            }
        }
    }
}

/// Elevates the current worker thread (`larp-relay` / `larp-land`): defaults
/// to `THREAD_PRIORITY_ABOVE_NORMAL` on all CPUs to avoid Windows MMCSS
/// real-time priority inversions (especially on hybrid P+E CPUs; credit:
/// Xmarc / @recompdev). Set `LARP_MMCSS_RELAY=1` to opt into `avrt.dll`
/// MMCSS `"Games"` registration.
fn boost_mmcss_games() -> MmcssGuard {
    static USE_MMCSS: OnceLock<bool> = OnceLock::new();
    let use_mmcss = *USE_MMCSS.get_or_init(|| match std::env::var("LARP_MMCSS_RELAY").ok().as_deref().map(str::trim) {
        Some("1" | "on" | "true" | "ON" | "TRUE") => true,
        _ => false,
    });
    use windows::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    if use_mmcss
        && !on_wine()
        && let Some(fns) = avrt_fns()
    {
        let mut task_index = 0u32;
        // SAFETY: `w!("Games")` is null-terminated UTF-16 and `task_index` is valid.
        let handle = unsafe { (fns.set)(w!("Games").as_ptr(), &mut task_index) };
        if !handle.is_null() {
            return MmcssGuard {
                task_handle: Some(handle),
            };
        }
    }
    // SAFETY: valid pseudo-handle to the current thread.
    unsafe {
        let cur = GetCurrentThread();
        let cur_prio = GetThreadPriority(cur);
        // THREAD_PRIORITY_ERROR_RETURN is i32::MAX.
        if cur_prio != i32::MAX && cur_prio < THREAD_PRIORITY_ABOVE_NORMAL.0 {
            let _ = SetThreadPriority(cur, THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
    MmcssGuard { task_handle: None }
}

/// The lander ([`late`]): resets the host lists of landed flights and keeps
/// them for reuse, as a queue does for the lists it ran
/// (`crate::list::recycle`: descriptor slots, scratch chunks, allocator
/// leases, each behind a lock of its own). A thread of its own, so that a
/// wait elsewhere (the helper's for the card or for a queue's release)
/// never leaves landed lists piling up with what they hold. It waits only
/// on the line's lock and [`LINE_LANDED`], and takes the whole list at
/// once; it is the only thread that takes from it, so nothing is given
/// back twice. No one waits for the list to drain: the count of lists in
/// the air ([`LATE_MOST`]) leaves landed lists out. It never ends; the
/// process ends it.
fn lander() {
    frame_thread();
    let _mmcss = boost_mmcss_games();
    loop {
        let landed = {
            let mut line = line();
            while line.landed.is_empty() {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            std::mem::take(&mut line.landed)
        };
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Land);
        for (at, lists, order) in landed {
            crate::list::recycle(lists, &order);
            LAND_STATS[1].fetch_max(at.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }
}

/// The thread that looks at what queues hold once something was landed
/// away from a queue's own calls ([`late`]; it takes locks a waiter may
/// hold). It never ends; the process ends it.
fn late_helper() {
    frame_thread();
    loop {
        {
            let mut line = line();
            while !line.poke {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            line.poke = false;
        }
        let _zone = larp_tracy::zone!("queues looked at after a landing");
        crate::queue::release_held(false, crate::queue::Releaser::Helper);
    }
}

/// Starts the threads of [`late`], once: the one that looks at what
/// queues hold, the lander, and the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "submissions: no thread to look at what queues hold once flights land");
        }
        // Without it landed lists would never come back for reuse.
        if let Err(e) = std::thread::Builder::new().name("larp-land".into()).spawn(lander) {
            fail(format_args!("no thread to reset the lists of landed submissions: {e}"));
        }
        tracing::debug!("submissions: sent to the card without a wait for each, landed by a thread of their own");
        // Without it nothing would ever land.
        if let Err(e) = std::thread::Builder::new().name("larp-relay".into()).spawn(relay_worker) {
            fail(format_args!("no thread to land submissions sent ahead: {e}"));
        }
    });
}

/// With [`late`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    if line.line.iter().any(|item| matches!(item, Late::Run(f) if f.queue == crate::queues::COMPUTE)) {
        crate::queues::settled();
    }
    let was_working = working(false);
    let zone = crate::submitzones::within(crate::submitzones::Kind::Landings);
    let waiting = std::time::Instant::now();
    let noted = crate::stall::doing(crate::stall::Doing::LineWait, why as u64);
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(noted);
    drop(line);
    drop(zone);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    note_hitch_us(HITCH_GPU_WAIT, us);
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`late`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
}

/// The thread that lands flights ([`late`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists is left to [`lander`], looking at what queues hold to
/// [`late_helper`].
fn relay_worker() {
    frame_thread();
    let _mmcss = boost_mmcss_games();
    let Some(host) = host() else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::own_thread();
    // Its merges spread over threads are counted apart from the submitting
    // thread's refreshes and snapshots.
    crate::shadow::wide_behind();
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead"));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<(usize, u64)>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some((flight.queue, flight.fence)),
                        _ => None,
                    })
                    .collect();
                // SAFETY: plain queries.
                let completed = host.fences.each_ref().map(|f| unsafe { f.GetCompletedValue() });
                let n = landable(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or((crate::queues::GRAPHICS, 0)));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes, _) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err((queue, target)) => {
                let waiting = std::time::Instant::now();
                // SAFETY: the flight's queue's fence and this thread's event.
                let waited = unsafe {
                    host.fences[queue].SetEventOnCompletion(target, event).map(|()| {
                        wait_card(event, "the relay");
                    })
                };
                if waited.is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`late`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards).
fn relay_hand_back(back: &[Declared]) {
    let _zone = larp_tracy::zone!("relay: hand back what shaders wrote");
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    if work.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    // Looked through without a lock: a piece that changes meanwhile (a
    // later flight writing, the title's bytes going in) is found now or by
    // that flight's landing, and the merge looks again under the lock.
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    let (mut now, mut title) = (Vec::new(), Vec::new());
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let mut written = 0;
        for (at, n) in found {
            written += shadow.relay_merge(at, n, &mut now, &mut title);
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
        let _ = (from, to);
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::debug!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles, {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         another copy {:.1}), a step of ours {:.1}, lists in the air {:.1}, \
         a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        s[WHY_MOST],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let most = LAND_STATS[0].swap(0, Ordering::Relaxed);
        let longest = LAND_STATS[1].swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let r = crate::queue::release_waited().map(|us| us as f64 / 1000.0 / frames);
        tracing::debug!(
            "landed lists: at most {most} waiting at once for their reset, {longest:.2} ms the longest from a landing to its reset; \
             waiting to look at what queues hold, per frame: the title's queue calls {:.2} ms, its presents {:.2}, \
             fence signals {:.2}, the thread that looks after a landing {:.2}, the memory value watcher {:.2}",
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
        );
    }
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::debug!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_FENCE],
        );
    }
    #[cfg(feature = "diagnostics")]
    {
        let r: Vec<u64> = READ_SETTLES.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        let n = r[0].max(1) as f64;
        tracing::debug!(
            "settles for title memory read per frame (with the relay): {:.1}, each {:.1} ms; flights in the air when \
             one began {:.1}, still in the air when it ended {:.1} (the card kept busy behind it), {:.1} of them \
             left nothing in the air (the card idle until the next submission is prepared); {:.1} ms of the \
             relay's waits for fetches of card copies' pieces ended inside them (a fetch runs behind every flight \
             sent before it, so pieces come down inside their own flight where they can); \
             of the settling submissions' steps, {:.0} of {:.0} came before the first one the flights block (those \
             could be done while waiting); settles for the sweep (at least {} ms apart): {:.2} a frame, {:.1} \
             ms a frame",
            r[0] as f64 / frames,
            r[3] as f64 / 1e3 / n,
            r[1] as f64 / n,
            r[2] as f64 / n,
            r[5] as f64 / frames,
            r[4] as f64 / 1e3 / frames,
            r[8] as f64 / n,
            r[9] as f64 / n,
            SWEEP_SETTLE_MS,
            r[6] as f64 / frames,
            r[7] as f64 / 1e3 / frames,
        );
        let l: Vec<u64> = FILL_LATE.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  fills of upload memory that met flights' writes when their submission began, per frame \
             (on: {}): {:.1}; done on the card in their list's prelude {:.1} ({:.3} MB, in {:.1} \
             lists' preludes, each a barrier that waits for the work before it, the copies and a barrier for the \
             scratch); the others on the CPU after the flights they meet: before their list's steps {:.1} waits \
             ({:.1} ms), the rest found those flights landed by then",
            u8::from(fill_late()),
            l[3] as f64 / frames,
            l[0] as f64 / frames,
            l[4] as f64 / 1e6 / frames,
            l[5] as f64 / frames,
            l[1] as f64 / frames,
            l[2] as f64 / 1e3 / frames,
        );
        tracing::debug!(
            "  tables' constant views in the fed graphics heap, read in the heap view with no copy: {:.1} a frame",
            CONSTANTS_IN_PLACE.swap(0, Ordering::Relaxed) as f64 / frames,
        );
        let c: Vec<f64> = CARD_CONSTANTS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "  constant views of bytes in a buffer on the card, a frame: tables' views of what flights write {:.1} \
             bound where they are, {:.1} copied on the card for not lying on 256 bytes, {:.1} for the view's room; \
             of memory the GPU owns {:.1} bound where they are, {:.1} copied for not lying on 256 bytes, {:.1} for \
             the view's room; root views of memory the GPU owns not on 256 bytes, copied {:.1}; of the tables' \
             views not on 256 bytes of their host buffer, {:.1} at a title address on 256 bytes, {:.1} inside a \
             piece: {:.1} filled on the CPU from its system copy (no copy), and copied on the card {:.1} of a \
             piece a program was declared to write, {:.1} with no scratch memory (a copy on the card is three \
             legacy barrier calls and ends an open render pass)",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11],
        );
        let w: Vec<f64> = WIDE_REFRESH.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64).collect();
        let lw: Vec<f64> = crate::watch::LOCK_WAITS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64).collect();
        tracing::debug!(
            "the refreshes spread over threads per frame: {:.1} flushes, {:.1} ms of wall time, \
             {:.0} jobs (a copy each) of {:.1} ms in all (so {:.1} threads at once on average), the longest job of each \
             flush {:.1} ms summed, the submitting thread in jobs itself {:.1} ms (it stood {:.1} ms waiting for the \
             others); waits for the guards' lock {:.1} ms ({:.0} of 0.1 ms or more), for the write-watch journal's {:.1} \
             ms ({:.0}), all threads",
            w[0] / frames,
            w[1] / 1e3 / frames,
            w[2] / frames,
            w[3] / 1e3 / frames,
            w[3] / w[1].max(1.0),
            w[4] / 1e3 / frames,
            w[5] / 1e3 / frames,
            (w[1] - w[5]).max(0.0) / 1e3 / frames,
            lw[0] / 1e3 / frames,
            lw[2] / frames,
            lw[1] / 1e3 / frames,
            lw[3] / frames,
        );
        let p = crate::shadow::wide_stats().map(|v| v as f64);
        let notes = crate::stall::notes();
        tracing::debug!(
            "  the threads kept for work spread over threads, per frame: calls from the submitting side {:.1}, {:.1} ms \
             of wall time, {:.1} ms of it waiting for the kept threads after its own jobs; calls from the thread that \
             lands flights {:.1}, {:.1} ms, {:.1} ms waiting; jobs of another call run by a caller {:.1}; the stall \
             diagnostic's notes {:.0} and lock takers noted {:.0}",
            p[0] / frames,
            p[1] / 1e3 / frames,
            p[2] / 1e3 / frames,
            p[3] / frames,
            p[4] / 1e3 / frames,
            p[5] / 1e3 / frames,
            p[6] / frames,
            notes[0] as f64 / frames,
            notes[1] as f64 / frames,
        );
        let g = crate::shadow::gaps_stats().map(|v| v as f64);
        tracing::debug!(
            "  refreshes around ranges shaders of flights in the air may be writing, per frame: {:.0}, in {:.0} gaps",
            g[0] / frames,
            g[1] / frames,
        );
        let d = crate::shadow::snap_stats().map(|v| v as f64);
        tracing::debug!(
            "  shader-written ranges declared per frame: {:.0} declarations (their time: the phase \
             \"submission: shader-written ranges declared\"; {:.1} ms waiting for the copy's declared ranges' lock, {:.1} for the flights' counts', {:.1} for the snapshot's), each finding {:.1} \
             declared ranges and {:.1} flights' counted ranges in its copy on average; {:.0} found the snapshot's memory \
             without its lock, {:.1} snapshot buffers made ({:.1} ms); {:.1} MB noted for snapshots, taken in {:.1} \
             takings of {:.1} ms",
            d[0] / frames,
            d[2] / 1e3 / frames,
            d[3] / 1e3 / frames,
            d[4] / 1e3 / frames,
            d[1] / d[0].max(1.0),
            d[11] / d[0].max(1.0),
            d[12] / frames,
            d[6] / frames,
            d[7] / 1e3 / frames,
            d[10] / 1e6 / frames,
            d[8] / frames,
            d[9] / 1e3 / frames,
        );
        let k: Vec<[f64; 2]> = crate::safecopy::NOT_IN_PLACE
            .iter()
            .map(|r| [r[0].swap(0, Ordering::Relaxed) as f64 / frames, r[1].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames])
            .collect();
        tracing::debug!(
            "reads of title memory through the kernel per frame, by why not in place: into title memory {:.0} \
             ({:.1} MB), the runtime changing the mapping {:.0} ({:.1} MB), the guards' lock held {:.0} ({:.1} MB), view \
             memory not read-only by us now (open for writing, absent, an alias) {:.0} ({:.1} MB), memory the guards \
             do not keep (write-watched heaps, windows) {:.0} ({:.1} MB)",
            k[0][0], k[0][1], k[2][0], k[2][1], k[3][0], k[3][1], k[4][0], k[4][1], k[5][0], k[5][1],
        );
        let c: Vec<u64> = CARD_ORDER.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  done on the card in queue order instead of settling, per frame: title buffer copies whose bytes \
             flights write (on: {}) {:.1} ({:.3} MB; with {:.1} card copies of their bytes into other \
             copies over the destination that the submission refreshes after the copy), {:.1} left to the settle; \
             refreshes over bytes another copy's shaders write (on: {}) {:.1} followed by card \
             copies ({:.3} MB; {:.1} of them of copies not in the card's memory: windows), {:.1} left to the settle \
             (the first ones of each kind are said once, with why); {:.1} steps taken off the plan after the asking \
             (the title wrote their source under the flights' writes: copies, refreshes and fills), \
             and the waits that made {:.1} ms",
            u8::from(copy_late()),
            c[0] as f64 / frames,
            c[1] as f64 / 1e6 / frames,
            c[8] as f64 / frames,
            c[2] as f64 / frames,
            u8::from(refresh_late()),
            c[3] as f64 / frames,
            c[4] as f64 / 1e6 / frames,
            c[9] as f64 / frames,
            c[5] as f64 / frames,
            c[6] as f64 / frames,
            c[7] as f64 / 1e3 / frames,
        );
        let r: Vec<f64> = RECHECK.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "  steps taken off the plan after the asking, per frame, by why their source counted as written under \
             the flights' writes (not write-watched / the asking did not cover it / a 64 KiB page of it written \
             since the copy took it): title buffer copies {:.1} / {:.1} / {:.1}, refreshes (by piece) {:.1} / {:.1} / \
             {:.1}, fills {:.1} / {:.1} / {:.1}",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
        );
        let f: Vec<u64> = READ_FIRST.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  the first blocked step of those settles, per frame: a fill of upload memory only one host copy's \
             shaders may write {:.1} (a copy on the card behind the flights could take it without the settle), \
             another fill {:.1}, a title buffer copy {:.1}, a read of ours {:.1}, a refresh of a copy over bytes \
             another copy's shaders write {:.1}, a step that may write title memory {:.1}; it read {:.3} MB on \
             average, and met {:.1} MB of declared shader writes",
            f[0] as f64 / frames,
            f[1] as f64 / frames,
            f[2] as f64 / frames,
            f[3] as f64 / frames,
            f[4] as f64 / frames,
            f[5] as f64 / frames,
            f[6] as f64 / 1e6 / n,
            f[7] as f64 / 1e6 / n,
        );
    }
    {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "the relay per frame: {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if inflight_fetch() {
            let i: Vec<f64> = INFLIGHT_STATS.iter().map(|i| i.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::debug!(
                "card copies' pieces fetched inside their flights per frame: {:.1} pieces \
                 ({:.2} MB) merged with no fetch of their own; {:.1} landings fetched after their flight (the wait above), {:.1} of \
                 them because a flight's pieces overflowed the slots",
                i[0],
                i[1] / (1 << 20) as f64,
                i[3],
                i[2],
            );
        }
    }
    {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::debug!(
            "title bytes put in under flights' shader writes per frame: {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
}

/// Appends `range` to the slot for `key` in `out`, creating the slot via
/// `make` on first sight and deduplicating identical ranges within it.
fn push_declared_range<T>(
    out: &mut Vec<(T, Vec<(usize, usize)>)>,
    by_key: &mut FastMap<usize, usize>,
    key: usize,
    make: impl FnOnce() -> T,
    range: (usize, usize),
) {
    if let Some(&idx) = by_key.get(&key) {
        let ranges = &mut out[idx].1;
        if !ranges.contains(&range) {
            ranges.push(range);
        }
    } else {
        let idx = out.len();
        by_key.insert(key, idx);
        out.push((make(), vec![range]));
    }
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList], writes: &[(usize, usize)]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    let mut by_shadow: FastMap<usize, usize> = FastMap::default();
    let mut add = |shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize| {
        push_declared_range(
            &mut back,
            &mut by_shadow,
            std::sync::Arc::as_ptr(shadow) as usize,
            || shadow.clone(),
            (address, address + len),
        );
    };
    let mut writes = writes.iter().copied().peekable();
    for (i, list) in runs.iter().enumerate() {
        if writes.peek().is_some_and(|&(list, _)| list == i) {
            let deferred = list.deferred();
            while let Some((_, index)) = writes.next_if(|&(list, _)| list == i) {
                let Step::GpuWrite(shadow, address, len) = &deferred.copies[index] else {
                    unreachable!("submitted list changed during preparation");
                };
                add(shadow, *address, *len);
            }
        }
        // What the list's card copies write ([`copy_late`]).
        if list.has_dirty(DIRTY_CARD_DECLARED) {
            for (shadow, address, len) in list.card_declared.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                add(shadow, *address, *len);
            }
        }
    }
    back
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    #[cfg(feature = "replay")]
    crate::sharpen::replay::record::land(list);
    // Diagnostics: the constants the list read in the heap view, against
    // what they held at its submission.
    #[cfg(feature = "diagnostics")]
    list.deferred().heap_constants.compare();
    let texture_backs = std::mem::take(&mut list.deferred().texture_backs);
    if !texture_backs.is_empty() {
        crate::copyback::ran(texture_backs);
    }
    let readback_backs = std::mem::take(&mut list.deferred().readback_backs);
    if !readback_backs.is_empty() {
        crate::copyback::readbacks::land(readback_backs);
    }
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    let _zone = larp_tracy::zone!("hand back what shaders wrote");
    // Every range first (the pieces that differ, found on several threads),
    // then the merges, in order. Each byte compared once: the world
    // declares dozens of views of its 174 MB heap that overlap almost
    // entirely, and comparing every one whole was gigabytes a frame
    // (0.3-0.5 s) for the few MB shaders wrote. Only ranges that overlap or
    // touch are joined: what lies between two was not given to shaders
    // (the snapshot does not hold it).
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            continue;
        }
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let written = shadow.copy_back_with(*from, to - from, found);
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
    }
    for (shadow, declared) in back {
        shadow.copy_back_done(declared);
    }
}

/// Whether pre-submission helper lists on `GRAPHICS` (`object_send`,
/// `texture_drain`, `mips_send`, `readback_up`) coalesce into the submission's
/// `ExecuteCommandLists` batch instead of submitting separate
/// `ExecuteCommandLists` calls (`LARP_COALESCE_SENDS`: default on; set `0`/`off` to disable).
fn coalesce_sends() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_COALESCE_SENDS")
            .is_ok_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Uploads can be followed by Shows for the same texture. Check the
/// newest textures first and bound the scan even for a large drain.
const MIP_SCAN: usize = 4;

/// Keep the first resolved slot for each texture. Build the index only
/// after the first successful insertion beyond the scan limit.
fn mip_texture_slot<T>(
    seen: &mut Vec<T>,
    index: &mut FastMap<usize, usize>,
    key: usize,
    key_of: impl Fn(&T) -> usize,
    make: impl FnOnce() -> Option<T>,
) -> Option<usize> {
    use std::collections::hash_map::Entry;

    let next = seen.len();
    if next <= MIP_SCAN {
        if let Some(i) = seen.iter().rposition(|entry| key_of(entry) == key) {
            return Some(i);
        }
        seen.push(make()?);
        if next == MIP_SCAN {
            index.extend(seen.iter().enumerate().map(|(i, entry)| (key_of(entry), i)));
        }
        return Some(next);
    }
    match index.entry(key) {
        Entry::Occupied(entry) => Some(*entry.get()),
        Entry::Vacant(entry) => {
            seen.push(make()?);
            entry.insert(next);
            Some(next)
        }
    }
}

/// Closed helper command lists built during a `GRAPHICS` submission that will
/// be prepended into its `ExecuteCommandLists` call to avoid separate
/// `ExecuteCommandLists` (`vkQueueSubmit`) round-trips.
#[derive(Default)]
struct PreludeSends {
    lists: Vec<Option<ID3D12CommandList>>,
    /// Loaded mip handles whose upload was deferred in `lists`; notified via
    /// `crate::mips::sent` immediately after `ExecuteCommandLists`.
    mips_sent: Vec<u64>,
    heap_scatter: Option<&'static HeapScatter>,
}

impl PreludeSends {
    fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }

    fn push(&mut self, list: ID3D12CommandList) {
        self.lists.push(Some(list));
    }

    fn finish(&mut self, host: &Host) {
        if let Some(scatter) = self.heap_scatter.take() {
            scatter.signal(host);
        }
        crate::mips::sent(&self.mips_sent);
        self.mips_sent.clear();
    }

    fn prepend_into(&mut self, target: &mut Vec<Option<ID3D12CommandList>>, ends: &mut [usize]) {
        prepend_batch(&mut self.lists, target, ends);
    }
}

/// Prepends `prefix` to `target` (preserving relative order in both) and
/// shifts every group-end index in `ends` by `prefix.len()`.
fn prepend_batch<T>(prefix: &mut Vec<T>, target: &mut Vec<T>, ends: &mut [usize]) {
    let n = prefix.len();
    if n == 0 {
        return;
    }
    prefix.append(target);
    std::mem::swap(prefix, target);
    for end in ends {
        *end += n;
    }
}

/// P0 (#5707): fires `heapfeed::executed` for a cut submission once its
/// lists are handed to the card, on every path past `heapfeed::cut` (else
/// `EXECUTED` would stick below `CUT` and direct writes would fall back
/// forever). Fire explicitly after the execute; the drop is only a backstop
/// (`fail` aborts instead of returning, so it never fires on failure).
struct CutExecuted {
    number: u64,
    fired: bool,
}

impl CutExecuted {
    fn executed(number: u64) -> Self {
        Self { number, fired: false }
    }

    fn fire(&mut self) {
        if !self.fired {
            self.fired = true;
            crate::heapfeed::executed(self.number);
        }
    }
}

impl Drop for CutExecuted {
    fn drop(&mut self) {
        self.fire();
    }
}

/// Query the supplied device, including WARP for offline preparation.
/// An inconclusive query leaves offline pipeline checks to the driver.
/// Adapted from hodenbaer (6d68f383, #1430).
pub fn mesh_shader_support(device: &ID3D12Device) -> Option<bool> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_6,
    };
    // SAFETY: each query writes its own structure of the given size.
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
            .ok()?;
        if options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
            return Some(false);
        }
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut model).cast(),
                size_of_val(&model) as u32,
            )
            .ok()?;
    }
    Some(model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0)
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mesh = mesh_shader_support(&self.device).unwrap_or(false);
            tracing::info!(supported = mesh, "host device: mesh shaders");
            mesh
        })
    }

    /// The host device as `ID3D12Device10` if it reports relaxed format
    /// casting (`D3D12_OPTIONS12.RelaxedFormatCastingSupported`): what makes
    /// a texture castable to formats outside its family
    /// (`crate::formatviews`); with the answer and whether the device has
    /// that interface. Asked once.
    pub(crate) fn format_casting(&self) -> (Option<&'static ID3D12Device10>, bool, bool) {
        static CASTING: OnceLock<(Option<ID3D12Device10>, bool, bool)> = OnceLock::new();
        let (device, relaxed, device10) = CASTING.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS12,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let relaxed = ok && options.RelaxedFormatCastingSupported.as_bool();
            let device = self.device.cast::<ID3D12Device10>().ok();
            let device10 = device.is_some();
            (device.filter(|_| relaxed), relaxed, device10)
        });
        (device.as_ref(), *relaxed, *device10)
    }

    /// The host device as `ID3D12Device10`, whose creation calls take a
    /// texture's first layout (`crate::resource` `host_texture`).
    pub(crate) fn device10(&self) -> Option<&'static ID3D12Device10> {
        static DEVICE: OnceLock<Option<ID3D12Device10>> = OnceLock::new();
        DEVICE.get_or_init(|| self.device.cast().ok()).as_ref()
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host device: depth bounds test");
            supported
        })
    }

    /// A new list, open for recording on one of this thread's allocators.
    #[track_caller]
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        self.counted_list(true, false)
    }

    /// A new list for either graphics (`compute = false`) or compute (`compute = true`).
    #[track_caller]
    pub(crate) fn new_list_for(&self, compute: bool) -> windows::core::Result<HostList> {
        self.counted_list(true, compute)
    }

    /// A new list, closed and on no allocator, as one given back is
    /// ([`HostList::release`]): [`HostList::reset`] opens it. For either
    /// graphics (`compute = false`) or compute (`compute = true`).
    #[track_caller]
    pub(crate) fn new_closed_list_for(&self, compute: bool) -> windows::core::Result<HostList> {
        self.counted_list(false, compute)
    }

    #[track_caller]
    fn counted_list(&self, open: bool, compute: bool) -> windows::core::Result<HostList> {
        crate::made::at("host list", 0);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list(open, compute);
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list of their own, for the card copies'
    /// lists ([`CardWork`], [`RelayFetch`]): sent and waited for on threads
    /// of their own, they keep their allocators.
    #[track_caller]
    fn own_pair(&self) -> Option<Prelude> {
        crate::made::at("allocator and list", 0);
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        match made {
            Ok(pair) => Some(pair),
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: no allocator and list");
                None
            }
        }
    }

    /// A closed list of `kind` (`crate::allocators`) on no allocator, for a
    /// list of ours opened on the allocators of the thread that records it
    /// (preludes, lists behind, the sends ahead of a submission).
    #[track_caller]
    fn closed_list(&self, kind: usize) -> Option<ID3D12GraphicsCommandList> {
        crate::made::at(if kind == crate::allocators::COPY { "copy list" } else { "list" }, 0);
        match crate::allocators::closed_list(kind, &self.device) {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "host lists: no list of our own");
                None
            }
        }
    }

    /// [`Host::closed_list`] for a host list's copy-back,
    /// counted as a prelude ([`LISTS`]).
    #[track_caller]
    fn copy_back_list(&self, compute: bool) -> Option<ID3D12GraphicsCommandList> {
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        self.closed_list(crate::queues::allocator_kind(compute))
    }

    /// A host list, open on one of this thread's allocators or closed on
    /// none.
    fn make_list(&self, open: bool, compute: bool) -> windows::core::Result<HostList> {
        let _zone = larp_tracy::zone!("host list made");
        let kind = crate::queues::allocator_kind(compute);
        let is_compute = kind == crate::allocators::COMPUTE;
        let (lease, list) = if open {
            let (lease, list) = crate::allocators::create(kind, &self.device)?;
            (Some(lease), list)
        } else {
            (None, crate::allocators::closed_list(kind, &self.device)?)
        };
        {
            #[cfg(feature = "diagnostics")]
            crate::passes::watch(&list);
            let list7 = list.cast::<ID3D12GraphicsCommandList7>()?;
            Ok(HostList {
                list,
                list7,
                compute: is_compute,
                deferred: Mutex::default(),
                held_lately: std::array::from_fn(|_| HeldSet::default()),
                used_lately_copy: Default::default(),
                used_lately_wanted: Default::default(),
                scratch: Mutex::default(),
                named: Mutex::default(),
                entries: Mutex::default(),
                away: Mutex::default(),
                twins: Mutex::default(),
                pass_state: std::sync::atomic::AtomicBool::new(false),
                uses_changed: std::sync::atomic::AtomicU64::new(0),
                texture_writes: std::sync::atomic::AtomicU64::new(0),
                behind: OnceLock::new(),
                leases: Mutex::new([lease, None]),
                pipelines: Mutex::default(),
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                card_constants: Mutex::default(),
                card_reads: Mutex::default(),
                rt_read: std::sync::atomic::AtomicBool::new(false),
                rt_write: std::sync::atomic::AtomicBool::new(false),
                repeat: std::sync::atomic::AtomicU8::new(0),
                card_fills: Mutex::default(),
                card_declared: Mutex::default(),
                card_closed: Mutex::default(),
                id: std::sync::atomic::AtomicU64::new(fresh_id()),
                refresh_epoch: std::sync::atomic::AtomicU64::new(0),
                indirect_epoch: std::sync::atomic::AtomicU64::new(0),
                gpu_work: std::sync::atomic::AtomicU8::new(GPU_EMPTY),
                synced_twin: Mutex::new(TwinSyncTracker::default()),
                barrier_batches: Mutex::default(),
                has_pending_barriers: std::sync::atomic::AtomicBool::new(false),
                pending_barriers: Mutex::default(),
                pending_close: std::sync::atomic::AtomicBool::new(false),
                dirty: std::sync::atomic::AtomicU16::new(0),
                _alive: Counted::new(),
                queries: crate::query::OnList::default(),
                zones: crate::cardzones::OnList::default(),
                notes: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                barrier_marks: Mutex::default(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: plain fences on our device.
                let fence = || unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok();
                let now = std::time::Instant::now();
                Some(CardClock {
                    fences: [fence()?, fence()?],
                    host: self.fences.clone(),
                    state: Mutex::new(ClockState {
                        sent: [0; 2],
                        idle: [Some(now); 2],
                        none: None,
                        waits: Default::default(),
                        held: [None; 2],
                        both: None,
                    }),
                    sent: [std::sync::Condvar::new(), std::sync::Condvar::new()],
                    waits: [std::sync::Condvar::new(), std::sync::Condvar::new()],
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            for queue in [crate::queues::GRAPHICS, crate::queues::COMPUTE] {
                let name = format!("larp-card-clock-{}", crate::queues::name(queue));
                if let Err(e) = std::thread::Builder::new().name(name).spawn(move || card_clock_watch(clock, queue)) {
                    tracing::warn!(error = %e, "card's clock: no thread; its idle times stay 0");
                }
                let name = format!("larp-card-clock-{}-held", crate::queues::name(queue));
                if let Err(e) = std::thread::Builder::new().name(name).spawn(move || card_clock_held(clock, queue)) {
                    tracing::warn!(error = %e, "card's clock: no thread; its held times stay 0");
                }
            }
        });
        Some(clock)
    }

    /// A list for the sends ahead of a submission ([`Host::small_send`]
    /// and the others), open on one of this thread's allocators: one whose
    /// submission has finished, or a new one. [`keep_small`] keeps it once
    /// it is closed and sent.
    fn small_list(&self) -> Option<Small> {
        self.small_list_for(false)
    }

    fn small_list_for(&self, compute: bool) -> Option<Small> {
        let kind = crate::queues::allocator_kind(compute);
        let is_compute = kind == crate::allocators::COMPUTE;
        let finished = FINISHED.load(Ordering::Acquire);
        let (leases, dropped_shadows, kept) = {
            let mut dropped_shadows = Vec::new();
            let pool_lock = if is_compute { &SMALL_COMPUTE_LISTS } else { &SMALL_LISTS };
            let mut pool = pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            let leases = completed_leases(pool.iter_mut().map(|(n, lease, ..)| (*n, lease)), finished);
            for (_, _, _, held) in pool.iter_mut().filter(|(n, ..)| *n <= finished) {
                if !held.is_empty() {
                    dropped_shadows.append(held);
                }
            }
            let kept = pool.iter().position(|(n, ..)| *n <= finished).map(|i| pool.swap_remove(i));
            (leases, dropped_shadows, kept)
        };
        drop(dropped_shadows);
        drop(leases);
        let list = match kept {
            Some((_, _, list, held)) => {
                drop(held);
                list
            },
            None => self.closed_list(kind)?,
        };
        match crate::submitzones::host(|| crate::allocators::open(kind, &list)) {
            Ok(lease) => Some((lease, list)),
            Err(e) => {
                tracing::warn!(error = %e, "submissions: a list sent ahead of one did not open");
                None
            }
        }
    }

    /// Records contiguous maintenance before the next title list or fence,
    /// on the preceding title recording if it still belongs to this group.
    fn flush_prelude(
        &self,
        queue: usize,
        number: u64,
        prelude: &mut Vec<PreludeWork<CardFill>>,
        tail: Option<&HostList>,
        lists: &mut Vec<Option<ID3D12CommandList>>,
    ) -> bool {
        if prelude.is_empty() {
            return false;
        }
        if let Some(title) = tail {
            let name = if matches!(prelude.as_slice(), [PreludeWork::TitleBarriers(_)]) {
                "layer: title's barriers"
            } else {
                "layer: submission maintenance"
            };
            // One mark for the entire appended sequence.
            crate::cardzones::own(title, name);
            Self::record_prelude(&title.list, prelude, Some(&title.list7));
            return false;
        }
        self.open_prelude(queue, prelude).close(number, lists);
        true
    }

    fn open_prelude(&self, queue: usize, prelude: &mut Vec<PreludeWork<CardFill>>) -> SubmissionTail<'static> {
        let compute = queue == crate::queues::COMPUTE && crate::queues::async_compute();
        let Some(small) = self.small_list_for(compute) else {
            fail(format_args!("no host list for the submission prelude"));
        };
        Self::record_prelude(&small.1, prelude, None);
        SubmissionTail::Prelude(compute, small)
    }

    fn record_prelude(
        list: &ID3D12GraphicsCommandList,
        prelude: &mut Vec<PreludeWork<CardFill>>,
        title: Option<&ID3D12GraphicsCommandList7>,
    ) {
        let standalone = (title.is_none() && prelude.iter().any(|work| !matches!(work, PreludeWork::Fills(_))))
            .then(|| list.cast().unwrap_or_else(|e| fail(format_args!("no host barrier interface ({e})"))));
        let list7 = title.or(standalone.as_ref());
        for work in prelude.drain(..) {
            if title.is_none() {
                let name = match &work {
                    PreludeWork::Sync => "layer: title's waits for earlier work, recorded again",
                    PreludeWork::TitleBarriers(_) => "layer: title's barriers",
                    PreludeWork::Fills(_) => "layer: preludes",
                };
                crate::cardzones::layer(list, false, name);
            }
            match work {
                PreludeWork::Sync => crate::barriers::sync_on(list7.expect("barrier interface for a repeated wait")),
                PreludeWork::TitleBarriers(batches) => {
                    let list7 = list7.expect("barrier interface for title barriers");
                    crate::barriers::record_batches(list7, &batches);
                }
                PreludeWork::Fills(fills) => {
                    // Adjacent fills use separate scratch allocations. Order
                    // their sources once and transition each scratch buffer
                    // once, after all its copies.
                    let mut chunks: FastSet<usize> = FastSet::default();
                    let mut read = Vec::new();
                    // SAFETY: the title lists keep the source and scratch
                    // buffers alive through the submission.
                    unsafe {
                        // Issue #206: `D3D12_RESOURCE_STATE_GENERIC_READ` includes
                        // `INDEX_BUFFER` and `PIXEL_SHADER_RESOURCE`, which are illegal on
                        // `D3D12_COMMAND_LIST_TYPE_COMPUTE` lists (`DXGI_ERROR_INVALID_CALL`).
                        let read_state = if list.GetType()
                            == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE
                        {
                            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
                                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                                | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
                                | D3D12_RESOURCE_STATE_COPY_SOURCE
                        } else {
                            D3D12_RESOURCE_STATE_GENERIC_READ
                        };
                        order_uav_inputs(list, fills.iter().map(|(_, _, shadow, _, _)| &shadow.buffer));
                        for (chunk, at, shadow, from, len) in fills {
                            list.CopyBufferRegion(&chunk, at, &shadow.buffer, from, len);
                            if chunks.insert(chunk.as_raw() as usize) {
                                read.push(transition(&chunk, D3D12_RESOURCE_STATE_COPY_DEST, read_state));
                            }
                        }
                        list.ResourceBarrier(&read);
                    }
                }
            }
            if title.is_none() {
                crate::cardzones::layer_close(list);
            }
        }
    }

    /// Ahead of submission `number`'s lists, and of the card's other copies
    /// ([`Host::card_before`]): the bytes of taken buffers of the
    /// write-combined heap and of buffer objects waiting to go up to their
    /// copies (`crate::shadow::owned_sends`, `crate::wcheap`,
    /// `crate::bufobj`).
    ///
    /// Buffer objects' and taken buffers' go to the copy queue
    /// ([`Host::copy_send`]), in the order they were taken, and order
    /// neither host queue: every host submission from this one on goes
    /// behind them ([`Host::behind_copies`]). Each was taken at the title's
    /// event for its bytes (a write lock's close, initial data, a use under
    /// an open lock), into a buffer of its own in the card's memory. On the
    /// console a CPU write there is seen by all GPU work that has not run, so
    /// the title itself keeps lists still to run from depending on those
    /// bytes as they were: a buffer object no shader writes (it leaves the
    /// class otherwise), and a taken ring member is written by the CPU again
    /// only once the lists of its last use are behind the title's latency
    /// limit, their async work joined to the graphics queue.
    /// Nothing the layer's own work in a list does reads or writes
    /// these copies (their shader writes are not declared, compared or
    /// copied back).
    ///
    /// A readback object's (`crate::copyback`) stays on the graphics queue
    /// behind every compute flight the card may still run: the layer copies
    /// it back behind its writers, and no rule of the title's read so far
    /// orders a CPU write into it against that.
    fn small_send(&self, number: u64, coalesce: Option<&mut PreludeSends>, batch: &mut CopyBatch) {
        let _zone = larp_tracy::zone!("small_send");
        let owned = if crate::shadow::owned_sends_waiting() { crate::shadow::owned_sends(number) } else { Vec::new() };
        if owned.is_empty() {
            return;
        }
        let (owned, up): (Vec<_>, Vec<_>) = owned.into_iter().partition(|send| send.copy.readback().is_some());
        // Flush any pending alias-pool tile mappings on the graphics queue
        // ahead of uploads into newly created tiled alias-pool buffers
        // (`shadow::owned_copy`), and order the copy queue behind `tiles_fence`
        // so it never writes into unmapped or still-in-flight aliased tiles.
        crate::poolheap::send(self);
        if !up.is_empty() {
            let copies: Vec<_> = up
                .iter()
                .map(|send| CopyUp {
                    class: if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken },
                    to: &send.copy.buffer,
                    from: &send.upload,
                    offset: send.offset,
                    at: 0,
                    len: send.len,
                })
                .collect();
            batch.record(self, &copies, true);
            // Until this submission has finished (it is counted started),
            // whose queue runs behind the copies: the copies they go into,
            // and the upload buffers of their own (an arena's piece is kept
            // by its arena until then).
            for send in up {
                if send.own_buffer() {
                    retire(send.upload);
                }
                retire(send.copy);
            }
        }
        self.readback_up_send(number, owned, coalesce);
    }

    fn readback_up_send(&self, number: u64, owned: Vec<crate::shadow::OwnedSend>, coalesce: Option<&mut PreludeSends>) {
        if owned.is_empty() {
            return;
        }
        self.graphics_send(crate::queues::SEND_READBACK, |t| {
            owned
                .iter()
                .any(|send| t.names(std::sync::Arc::as_ptr(&send.copy) as usize))
        });
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list to send readback objects' bytes up"));
        };
        let ahead = coalesce.is_none();
        crate::cardzones::layer(&list, ahead, "layer: readback objects' bytes up");
        // SAFETY: the list's last submission finished; live buffers (held
        // with the list until this one has).
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                // What shaders of submissions before wrote, first.
                order_uav_inputs(&list, owned.iter().map(|send| &send.copy.buffer));
                // In the order they were made: a later one holds later bytes.
                for send in &owned {
                    list.CopyBufferRegion(&send.copy.buffer, 0, &send.upload, send.offset, send.len);
                }
                if !ahead {
                    // Coalesced into the submission's `ExecuteCommandLists` batch:
                    // transition back to `COMMON` explicitly so subsequent lists
                    // in the same batch observe the copied bytes (no submit-end decay).
                    let mut seen = std::collections::HashSet::with_capacity(owned.len());
                    let to_common: Vec<D3D12_RESOURCE_BARRIER> = owned
                        .iter()
                        .filter(|send| seen.insert(send.copy.buffer.as_raw() as usize))
                        .map(|send| {
                            transition(&send.copy.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)
                        })
                        .collect();
                    if !to_common.is_empty() {
                        list.ResourceBarrier(&to_common);
                    }
                }
                crate::cardzones::layer_close(&list);
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    list.Close()?;
                    if let Some(batch) = coalesce {
                        batch.push(list.cast()?);
                    } else {
                        crate::residency::execute(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
                    }
                    Ok(())
                })?;
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("readback objects' bytes could not be sent up ({e})"));
        }
        if ahead {
            self.card_sent(crate::queues::GRAPHICS);
        } else {
            crate::cardzones::layer_prepend(&list, crate::queues::GRAPHICS);
        }
        let mut held: Vec<std::sync::Arc<crate::shadow::Shadow>> = Vec::with_capacity(owned.len());
        for send in owned {
            // Until this submission has finished (it is counted started);
            // an arena's piece is kept by its arena until then.
            if send.own_buffer() {
                retire(send.upload);
            }
            held.push(send.copy);
        }
        keep_small(number, (lease, list), held);
    }

    /// Drains the fed heap during preparation and again before recording the
    /// queue dependencies. Keep the ordering of the two drains even when one
    /// scatters on graphics and the other uploads on the copy queue.
    fn heap_send(&self, number: u64, mut prelude: Option<&mut PreludeSends>, batch: &mut CopyBatch) {
        crate::heapfeed::send(number, |copies| {
            if self.heap_scatter_send(number, copies, prelude.as_deref_mut(), batch) {
                return;
            }
            if let Some(sends) = prelude
                && sends.heap_scatter.is_some()
            {
                batch.flush(self, number);
                self.flush_prelude_sends(sends);
            }
            if let Some(scatter) = HEAP_SCATTER.get().and_then(Option::as_ref) {
                scatter.before_heap_copy(self);
            }
            batch.record(self, copies, false);
        });
    }

    /// Keeps the surviving, disjoint bytes from the normal copy plan and
    /// groups them by upload buffer for the compute shader. Unsupported
    /// ranges and unavailable GPU resources use the regular copy queue.
    fn heap_scatter_send(
        &self,
        number: u64,
        copies: &[CopyUp<&ID3D12Resource>],
        prelude: Option<&mut PreludeSends>,
        batch: &mut CopyBatch,
    ) -> bool {
        if copies.len() < 64 || !heap_scatter_on() {
            return false;
        }
        let dst = copies[0].to;
        if copies.iter().any(|copy| {
            !matches!(copy.class, CopyClass::Heap)
                || copy.to != dst
                || copy.len == 0
                || (copy.at | copy.offset | copy.len) & 3 != 0
                || copy.at.saturating_add(copy.len) > u64::from(u32::MAX)
                || copy.offset.saturating_add(copy.len) > u64::from(u32::MAX)
        }) {
            return false;
        }
        let Some(scatter) = HEAP_SCATTER.get_or_init(|| HeapScatter::init(self)).as_ref() else {
            return false;
        };
        let _zone = larp_tracy::zone!("heap scatter upload");
        const CHUNK_BYTES: u64 = 16 * 1024;
        let upload = |index: usize| copies[index].upload();
        let plan = copy_stream::prepare(copies.len(), upload);
        let mut sources = FastMap::default();
        let mut groups: Vec<(&ID3D12Resource, Vec<ScatterEntry>)> = Vec::new();
        let mut sent_copies = 0;
        let mut sent_bytes = 0;
        plan.emit(upload, |index, at, offset, len| {
            let source = copies[index].from;
            let group = *sources.entry(source.as_raw() as usize).or_insert_with(|| {
                let group = groups.len();
                groups.push((source, Vec::new()));
                group
            });
            let entries = &mut groups[group].1;
            let mut done = 0;
            while done < len {
                let chunk = (len - done).min(CHUNK_BYTES);
                entries.push(ScatterEntry {
                    src_off: (offset + done) as u32,
                    dst_off: (at + done) as u32,
                    len_dw: (chunk / 4) as u32,
                    _pad: 0,
                });
                done += chunk;
            }
            sent_copies += 1;
            sent_bytes += len;
        });
        let entries_len: usize = groups.iter().map(|(_, entries)| entries.len()).sum();
        if entries_len == 0 || entries_len > MAX_SCATTER_ENTRIES {
            return false;
        }
        let need_bytes = (entries_len * std::mem::size_of::<ScatterEntry>()) as u64;
        let Some((entries_va, data)) = scatter.acquire(self, number, need_bytes) else {
            return false;
        };
        let Some((lease, list)) = self.small_list() else {
            return false;
        };
        let ahead = prelude.is_none();
        self.graphics_send(crate::queues::SEND_COPIES, |_| true);
        if ahead {
            batch.flush(self, number);
            self.behind_copies(crate::queues::GRAPHICS);
        }
        crate::cardzones::layer(&list, ahead, "layer: heap scatter upload");
        // SAFETY: both the staging sources and the mapped entry area live
        // until this submission finishes. The plan provides disjoint writes.
        let recorded = unsafe {
            crate::submitzones::host(|| -> windows::core::Result<()> {
                list.ResourceBarrier(&[transition(
                    dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                list.SetComputeRootSignature(&scatter.root);
                list.SetPipelineState(&scatter.pso);
                list.SetComputeRootShaderResourceView(1, entries_va);
                list.SetComputeRootUnorderedAccessView(3, dst.GetGPUVirtualAddress());
                let mut entry = 0;
                for (source, entries) in &groups {
                    let end = entry + entries.len();
                    let (base, count) = checked_scatter_range(entry, end).expect("validated scatter entry count");
                    std::ptr::copy_nonoverlapping(entries.as_ptr(), data.cast::<ScatterEntry>().add(entry), entries.len());
                    list.SetComputeRootShaderResourceView(2, source.GetGPUVirtualAddress());
                    let mut dispatched = 0;
                    while dispatched < count {
                        let chunk = (count - dispatched).min(65_535);
                        let constants = [base + dispatched, base + count];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(chunk, 1, 1);
                        dispatched += chunk;
                    }
                    entry = end;
                }
                list.ResourceBarrier(&[transition(
                    dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
                )]);
                if !ahead {
                    // Later lists in this batch may read through a typed
                    // alias placed over the fed heap at another alignment.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                        ..Default::default()
                    }]);
                }
                crate::cardzones::layer_close(&list);
                list.Close()?;
                if let Some(batch) = prelude {
                    batch.push(list.cast()?);
                    batch.heap_scatter = Some(scatter);
                } else {
                    crate::residency::execute(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
                    scatter.signal(self);
                }
                Ok(())
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("heap scatter could not be sent on the graphics queue ({e})"));
        }
        if ahead {
            self.card_sent(crate::queues::GRAPHICS);
        } else {
            crate::cardzones::layer_prepend(&list, crate::queues::GRAPHICS);
        }
        keep_small(number, (lease, list), Vec::new());
        COPY_COUNTS[2 * CopyClass::Heap as usize].fetch_add(sent_copies, Ordering::Relaxed);
        COPY_COUNTS[2 * CopyClass::Heap as usize + 1].fetch_add(sent_bytes, Ordering::Relaxed);
        true
    }

    /// A list of the copy queue's for [`Host::copy_send`], open on one of
    /// this thread's copy allocators: one whose submission has finished, or
    /// a new one. [`keep_copy`] keeps it once it is closed and sent.
    fn copy_list(&self) -> Option<Small> {
        let finished = FINISHED.load(Ordering::Acquire);
        let (leases, kept) = {
            let mut pool = COPY_LISTS.lock().unwrap_or_else(|e| e.into_inner());
            let leases = completed_leases(pool.iter_mut().map(|(n, lease, _)| (*n, lease)), finished);
            let kept = pool.iter().position(|(n, ..)| *n <= finished).map(|i| pool.swap_remove(i).2);
            (leases, kept)
        };
        drop(leases);
        let list = match kept {
            Some(list) => list,
            None => self.closed_list(crate::allocators::COPY)?,
        };
        match crate::submitzones::host(|| crate::allocators::open(crate::allocators::COPY, &list)) {
            Ok(lease) => Some((lease, list)),
            Err(e) => {
                tracing::warn!(error = %e, "copy queue: no list");
                None
            }
        }
    }

    /// Ahead of submission `number`'s lists, under the submission lock:
    /// `copies` go to the copy queue in one list. For each destination byte
    /// only the last upload wins ([`copy_spans`]), so the list has disjoint
    /// writes. Separate sends keep their execution boundaries and order.
    /// Submission preparation signals the copy queue's fence once behind
    /// uploads of all classes ([`Host::signal_copies`]). The lists
    /// are used again once submission `number` has finished; what they read
    /// and write (the upload buffers and the destinations) is the caller's
    /// to keep until then.
    #[cfg_attr(not(test), allow(dead_code))] // Standalone sends in wait_test_support.
    pub(crate) fn copy_send<R: std::borrow::Borrow<ID3D12Resource>>(&self, number: u64, copies: &[CopyUp<R>]) {
        let mut batch = CopyBatch::new();
        batch.record(self, copies, false);
        batch.flush(self, number);
    }

    /// Signals [`Host::copy_fence`] once behind any unsignalled copy-queue
    /// work so [`Host::copy_queue`] can advance and signal concurrently with
    /// CPU submission preparation. Called under the submission lock, as
    /// [`Host::copy_send`] is.
    fn signal_copies(&self) {
        if COPIES_UNSIGNALLED.swap(false, Ordering::Relaxed) {
            let value = self.copy_sent.load(Ordering::Acquire) + 1;
            // SAFETY: our queue and its fence.
            if let Err(e) = unsafe { self.copy_queue.Signal(&self.copy_fence, value) } {
                fail(format_args!("the copy queue's fence could not be signalled ({e})"));
            }
            self.copy_sent.store(value, Ordering::Release);
            COPY_COUNTS[COPY_SIGNAL_COUNT].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// copy queue has run everything sent to it so far ([`Host::copy_send`]):
    /// the copy queue's fence signalled behind what it was sent since its
    /// last signal, and a wait on the queue for that value, unless the
    /// queue was told to wait for that much before or the fence has reached
    /// it. Counted ([`COPY_WAITS`]) where the queue was not behind it yet.
    /// Called under the submission lock, as [`Host::copy_send`] is; taken
    /// under the lock of [`Host::copy_waited`], so that whatever any thread
    /// sends to the queue after it returns is behind the copies.
    fn behind_copies(&self, queue: usize) {
        self.signal_copies();
        let value = self.copy_sent.load(Ordering::Acquire);
        let mut waited = self.copy_waited.lock().unwrap_or_else(|e| e.into_inner());
        if value <= waited[queue] {
            return;
        }
        waited[queue] = value;
        COPY_WAITS[0].fetch_add(1, Ordering::Relaxed);
        // SAFETY: a plain query.
        if unsafe { self.copy_fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and the copy queue's fence, at a value whose
        // signal is on the copy queue.
        if let Err(e) = unsafe { self.queues[queue].Wait(&self.copy_fence, value) } {
            fail(format_args!("a host queue could not be told to wait for the copy queue ({e})"));
        }
        COPY_WAITS[1].fetch_add(1, Ordering::Relaxed);
        crate::cardzones::behind(queue, crate::cardzones::WAIT_COPY);
    }

    /// Ahead of submission `number`'s lists and of everything else of it:
    /// the pieces' bytes waiting to go up (`crate::pieces`), on the copy
    /// queue, as the title's pager puts its page mappings on a copy queue of
    /// its own that nothing orders against its other queues. Every host
    /// submission from this one on goes behind them
    /// ([`Host::behind_copies`]).
    ///
    /// A piece's memory is a chunk of a reserved buffer, mapped on the
    /// graphics queue (`crate::sparse`): the mappings of every chunk taken
    /// so far go out first here, which holds those of every copy taken (a
    /// piece takes its chunks before its bytes are queued), and the copy
    /// queue goes behind them ([`Host::copies_behind_tiles`]).
    fn pieces_send(&self, batch: &mut CopyBatch) {
        let _zone = larp_tracy::zone!("pieces_send");
        let copies = crate::pieces::take();
        if copies.is_empty() {
            return;
        }
        crate::sparse::send(self);
        batch.record(self, &copies, true);
        crate::pieces::sent(&copies);
        // Until this submission has finished (it is counted started), whose
        // queue runs behind the copies: the upload memory, and the buffer
        // written (a piece's own buffer is let go when its piece's release
        // has settled, which can be before the copy has run).
        for c in copies {
            retire(c.from);
            retire(c.to);
        }
    }

    /// Ahead of submission `number`'s lists: what waits in
    /// `crate::texevents`. The slots showing textures whose memory was
    /// released keep them for the lists that may still read them
    /// (`crate::texevents::linger`), and are made null last here, once
    /// those have finished; one list moves the textures filled again to
    /// the copy state, copies every upload, and moves every texture of the
    /// drain to the shader-read state, where they stay; then the slots the
    /// events wrote are made, but those held on what they showed
    /// (`crate::texevents::hold`); then the held slots whose texture's
    /// copy now runs before every list that may read them, or whose texture
    /// left the registry.
    fn texture_send(&self, number: u64, mut coalesce: Option<&mut PreludeSends>) {
        let _zone = larp_tracy::zone!("texture_send");
        // The mip handles' first: a handle's slots are made again after its
        // texture's copies, under the same holds.
        self.mips_send(number, coalesce.as_deref_mut());
        if let Some(drained) = crate::texevents::take() {
            self.texture_drain(number, drained, coalesce);
        }
        let due = crate::texevents::due();
        if !due.is_empty() {
            let began = std::time::Instant::now();
            for handle in due {
                crate::descriptor::mirror_now(handle);
                crate::texevents::tried(handle);
            }
            crate::texevents::flips_took(began.elapsed().as_micros() as u64);
        }
        // Last, so that a slot held on a released texture is flipped
        // first: the slots whose released texture no list reads any more.
        for (handle, hosted) in crate::texevents::lingered(finished()) {
            // (A slot shows only a texture that was made.)
            if let Some(texture) = hosted.made()
                && crate::descriptor::unmake_shown(handle, texture)
            {
                crate::slotfree::nulled(
                    handle,
                    false,
                    || "a released texture of the registry".to_string(),
                    || "by the end of a linger".to_string(),
                );
                crate::texevents::nulled();
            }
        }
    }

    /// [`Host::texture_send`]'s drain of what the events queued.
    fn texture_drain(&self, number: u64, drained: crate::texevents::Drained, coalesce: Option<&mut PreludeSends>) {
        // Slots showing a texture whose memory was released keep it for
        // the lists that may still read them (`crate::texevents::linger`).
        for (handle, hosted) in drained.unbind {
            crate::texevents::linger(handle, hosted, number);
        }
        // Each texture moves once to the copy state and once out of it.
        // A texture with no host copy has no work to record.
        let mut seen = FastSet::default();
        let textures: Vec<_> = drained.uploads.iter()
            .map(|u| &*u.hosted)
            .filter(|h| seen.insert(std::ptr::from_ref(*h) as usize))
            .filter_map(|h| Some((h, h.texture(crate::texevents::Maker::Drain)?)))
            .collect();
        if !textures.is_empty() {
            // These textures may be named by views in heaps, which are
            // not tracked per flight.
            self.graphics_send(crate::queues::SEND_EVENT_TEXTURES, |_| false);
            let read = crate::texevents::shader_read();
            let Some((lease, list)) = self.small_list() else {
                fail(format_args!("no host list for the texture events' uploads"));
            };
            let ahead = coalesce.is_none();
            crate::cardzones::layer(&list, ahead, "layer: texture uploads");
            let to_copy: Vec<D3D12_RESOURCE_BARRIER> = textures
                .iter()
                .filter(|(h, _)| h.ready())
                .map(|(_, texture)| transition(texture, read, D3D12_RESOURCE_STATE_COPY_DEST))
                .collect();
            let to_read: Vec<D3D12_RESOURCE_BARRIER> =
                textures.iter().map(|(_, texture)| transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, read)).collect();
            // SAFETY: the list's last submission finished; live textures and
            // upload buffers (retired below, held by the drain until then),
            // footprints inside them.
            let sent = unsafe {
                (|| -> windows::core::Result<()> {
                    if !to_copy.is_empty() {
                        list.ResourceBarrier(&to_copy);
                    }
                    for upload in &drained.uploads {
                        let Some((buffer, copies)) = upload.copies() else { continue };
                        let Some(texture) = upload.hosted.made() else { continue };
                        for (subresource, footprint) in copies {
                            let to = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(texture),
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                            };
                            let from = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(buffer),
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                            };
                            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                        }
                    }
                    if !to_read.is_empty() {
                        list.ResourceBarrier(&to_read);
                    }
                    crate::cardzones::layer_close(&list);
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        list.Close()?;
                        if let Some(batch) = coalesce {
                            batch.push(list.cast()?);
                        } else {
                            crate::residency::execute(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
                        }
                        Ok(())
                    })?;
                    Ok(())
                })()
            };
            if let Err(e) = sent {
                fail(format_args!("the texture events' uploads could not be sent ({e})"));
            }
            for (h, _) in &textures {
                h.set_sent(number);
            }
            if ahead {
                self.card_sent(crate::queues::GRAPHICS);
            } else {
                crate::cardzones::layer_prepend(&list, crate::queues::GRAPHICS);
            }
            keep_small(number, (lease, list), Vec::new());
        }
        // Until this submission has finished (it is counted started).
        // Each arena buffer once: uploads share them (larpcity/larp#5399).
        retire_unique_upload_buffers(
            drained.uploads.into_iter().filter_map(|upload| upload.buffer()),
        );
        for handle in drained.mirrors {
            crate::descriptor::remake(handle, crate::descriptor::host::By::Drain);
        }
        // (`LARP_FILLED_LEVELS`) Slots whose texture's first level with bytes changed.
        for handle in drained.remakes {
            crate::descriptor::remake(handle, crate::descriptor::host::By::Drain);
        }
    }

    /// [`Host::texture_send`]'s part for the mip handles (`crate::mips`):
    /// one list makes their queued uploads and card copies in the order
    /// they were queued, each texture moved to the copy state it needs
    /// (destination, or source for a card copy) from the state the last op
    /// left it in (one never drained is in the copy-destination state, one
    /// drained in its resting state, `crate::texevents::Hosted::rest`), and
    /// every texture of the list to its resting state at its end. A texture
    /// that became a handle's
    /// is recorded as copied ahead of this submission, becomes the handle's
    /// entry if it waited behind it (`crate::texevents::handle_shows`:
    /// exchanged while no drain had sent it), and the slots
    /// showing the handle are made again ([`crate::texevents::hold`] keeps
    /// each on its old texture until the new one's copies run before every
    /// list that can read it).
    fn mips_send(&self, number: u64, mut coalesce: Option<&mut PreludeSends>) {
        use crate::mips::Op;
        use crate::texevents::Hosted;
        // The kept textures' look at the card's memory, once a submission.
        crate::mips::submission();
        let ops = crate::mips::take();
        if ops.is_empty() {
            return;
        }
        let _zone = larp_tracy::zone!("mips: the handles' copies");
        crate::mips::prepare_burst(&ops);
        struct Seen {
            hosted: std::sync::Arc<Hosted>,
            texture: ID3D12Resource,
            state: D3D12_RESOURCE_STATES,
        }
        // Keep the Arc pointer identity used by the batch index (larpcity #4404).
        fn find(
            seen: &mut Vec<Seen>,
            seen_idx: &mut FastMap<usize, usize>,
            hosted: &std::sync::Arc<Hosted>,
        ) -> Option<usize> {
            mip_texture_slot(
                seen,
                seen_idx,
                std::sync::Arc::as_ptr(hosted) as usize,
                |s| std::sync::Arc::as_ptr(&s.hosted) as usize,
                || {
                    let texture = hosted.texture(crate::texevents::Maker::Drain)?.clone();
                    let state = if hosted.ready() {
                        hosted.rest()
                    } else {
                        D3D12_RESOURCE_STATE_COPY_DEST
                    };
                    Some(Seen {
                        hosted: hosted.clone(),
                        texture,
                        state,
                    })
                },
            )
        }
        fn move_to(seen: &mut [Seen], i: usize, state: D3D12_RESOURCE_STATES, barriers: &mut Vec<D3D12_RESOURCE_BARRIER>) {
            if seen[i].state != state {
                barriers.push(transition(&seen[i].texture, seen[i].state, state));
                seen[i].state = state;
            }
        }
        let ahead = coalesce.is_none();
        self.graphics_send(crate::queues::SEND_MIP_HANDLES, |_| false);
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list for the mip handles' copies"));
        };
        crate::cardzones::layer(&list, ahead, "layer: mip handles' copies");
        let mut seen: Vec<Seen> = Vec::new();
        let mut seen_idx: FastMap<usize, usize> = FastMap::default();
        let mut shows = Vec::new();
        let mut buffers = Vec::new();
        let mut gpu_holds = Vec::new();
        // Pre-resolve every op's texture index once in O(1) so wave-batched
        // barriers can run without re-hashing or re-allocating.
        #[derive(Clone, Copy)]
        enum ResolvedOp<'a> {
            Upload { op_idx: usize, into: usize },
            GpuUpload { prepared: &'a crate::detile_gpu::Prepared, subresource: u32, into: usize },
            Copy { op_idx: usize, from: usize, into: usize },
        }
        let mut resolved: Vec<ResolvedOp> = Vec::with_capacity(ops.len());
        for (op_idx, op) in ops.iter().enumerate() {
            match op {
                Op::Upload { into, buffer, .. } => {
                    buffers.push(buffer.clone());
                    if let Some(i) = find(&mut seen, &mut seen_idx, into) {
                        resolved.push(ResolvedOp::Upload { op_idx, into: i });
                    }
                }
                Op::GpuUpload { into, prepared, subresource } => {
                    buffers.push(prepared.raw.clone());
                    gpu_holds.push((prepared.output.clone(), prepared.scratch_hold()));
                    if let Some(i) = find(&mut seen, &mut seen_idx, into) {
                        resolved.push(ResolvedOp::GpuUpload { prepared, subresource: *subresource, into: i });
                    }
                }
                Op::Copy { from, into, .. } => {
                    if let (Some(f), Some(i)) = (
                        find(&mut seen, &mut seen_idx, from),
                        find(&mut seen, &mut seen_idx, into),
                    ) {
                        resolved.push(ResolvedOp::Copy { op_idx, from: f, into: i });
                    }
                }
                Op::Shows { handle, hosted } => {
                    let _ = find(&mut seen, &mut seen_idx, hosted);
                    shows.push((*handle, hosted.clone()));
                }
            }
        }
        // SAFETY: the list's last submission finished; live textures and
        // upload buffers (retired below, held until then), footprints and
        // subresources inside them.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                let mut barriers = Vec::new();
                let mut wave_state: Vec<Option<D3D12_RESOURCE_STATES>> = vec![None; seen.len()];
                let mut wave_touched: Vec<usize> = Vec::new();
                let mut wave_ops: Vec<ResolvedOp> = Vec::new();
                let flush_wave = |seen: &mut [Seen],
                                  wave_state: &mut [Option<D3D12_RESOURCE_STATES>],
                                  wave_touched: &mut Vec<usize>,
                                  wave_ops: &mut Vec<ResolvedOp>,
                                  barriers: &mut Vec<D3D12_RESOURCE_BARRIER>| {
                    if wave_ops.is_empty() {
                        return;
                    }
                    for idx in wave_touched.drain(..) {
                        if let Some(want) = wave_state[idx].take() {
                            move_to(seen, idx, want, barriers);
                        }
                    }
                    if !barriers.is_empty() {
                        list.ResourceBarrier(barriers);
                        barriers.clear();
                    }
                    // Only private scratch writes can move ahead. Keep the
                    // existing wave boundaries and all texture copies in order.
                    crate::detile_gpu::record_wave(&list, wave_ops, |rop| match *rop {
                        ResolvedOp::GpuUpload { prepared, .. } => Some(prepared),
                        _ => None,
                    }, |&rop| {
                        match rop {
                            ResolvedOp::Upload { op_idx, into } => {
                                if let Op::Upload { buffer, copies, .. } = &ops[op_idx] {
                                    for &(subresource, footprint) in copies {
                                        let to = D3D12_TEXTURE_COPY_LOCATION {
                                            pResource: std::mem::transmute_copy(&seen[into].texture),
                                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                                        };
                                        let from = D3D12_TEXTURE_COPY_LOCATION {
                                            pResource: std::mem::transmute_copy(buffer),
                                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                                        };
                                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                    }
                                }
                            }
                            ResolvedOp::GpuUpload { prepared, subresource, into } => {
                                let to = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&seen[into].texture),
                                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                                };
                                let from = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&prepared.output),
                                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: prepared.footprint },
                                };
                                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                            }
                            ResolvedOp::Copy { op_idx, from: f, into: i } => {
                                if let Op::Copy { subresources, .. } = &ops[op_idx] {
                                    for &(source, destination) in subresources {
                                        let to = D3D12_TEXTURE_COPY_LOCATION {
                                            pResource: std::mem::transmute_copy(&seen[i].texture),
                                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: destination },
                                        };
                                        let from = D3D12_TEXTURE_COPY_LOCATION {
                                            pResource: std::mem::transmute_copy(&seen[f].texture),
                                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: source },
                                        };
                                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                    }
                                }
                            }
                        }
                    });
                    wave_ops.clear();
                };
                for rop in resolved {
                    match rop {
                        ResolvedOp::Upload { into, .. } | ResolvedOp::GpuUpload { into, .. } => {
                            if wave_state[into].is_some_and(|s| s != D3D12_RESOURCE_STATE_COPY_DEST) {
                                flush_wave(&mut seen, &mut wave_state, &mut wave_touched, &mut wave_ops, &mut barriers);
                            }
                            if wave_state[into].is_none() {
                                wave_state[into] = Some(D3D12_RESOURCE_STATE_COPY_DEST);
                                wave_touched.push(into);
                            }
                            wave_ops.push(rop);
                        }
                        ResolvedOp::Copy { op_idx, from, into } => {
                            let conflict = from == into
                                || wave_state[from].is_some_and(|s| s != D3D12_RESOURCE_STATE_COPY_SOURCE)
                                || wave_state[into].is_some_and(|s| s != D3D12_RESOURCE_STATE_COPY_DEST);
                            if conflict {
                                flush_wave(&mut seen, &mut wave_state, &mut wave_touched, &mut wave_ops, &mut barriers);
                            }
                            if from != into {
                                if wave_state[from].is_none() {
                                    wave_state[from] = Some(D3D12_RESOURCE_STATE_COPY_SOURCE);
                                    wave_touched.push(from);
                                }
                                if wave_state[into].is_none() {
                                    wave_state[into] = Some(D3D12_RESOURCE_STATE_COPY_DEST);
                                    wave_touched.push(into);
                                }
                            }
                            wave_ops.push(ResolvedOp::Copy { op_idx, from, into });
                        }
                    }
                }
                flush_wave(&mut seen, &mut wave_state, &mut wave_touched, &mut wave_ops, &mut barriers);
                for i in 0..seen.len() {
                    let rest = seen[i].hosted.rest();
                    move_to(&mut seen, i, rest, &mut barriers);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                crate::cardzones::layer_close(&list);
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    list.Close()?;
                    if let Some(batch) = coalesce.as_deref_mut() {
                        batch.push(list.cast()?);
                    } else {
                        crate::residency::execute(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
                    }
                    Ok(())
                })?;
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("the mip handles' copies could not be sent ({e})"));
        }
        for s in &seen {
            s.hosted.drained();
        }
        for (_, hosted) in &shows {
            hosted.set_sent(number);
        }
        crate::texevents::handles_sent(&shows);
        let handles: Vec<u64> = shows.iter().map(|(handle, _)| *handle).collect();
        // Publish the card reads only after ExecuteCommandLists, including
        // when this prelude is coalesced with a later graphics submission.
        if let Some(batch) = coalesce.as_deref_mut() {
            batch.mips_sent.extend_from_slice(&handles);
        } else {
            crate::mips::sent(&handles);
        }
        if ahead {
            self.card_sent(crate::queues::GRAPHICS);
        } else {
            crate::cardzones::layer_prepend(&list, crate::queues::GRAPHICS);
        }
        keep_small(number, (lease, list), Vec::new());
        // Until this submission has finished (it is counted started).
        // Each arena buffer once: uploads share them (larpcity/larp#5399).
        retire_unique_upload_buffers(buffers);
        // The GPU detiles' scratch outputs, each arena once: the hold beside
        // each buffer keeps its arena alive until this
        // submission has finished, as the upload buffers above.
        let (gpu_holds, _gpu_bytes) = dedup_buffers_by_key(
            gpu_holds,
            |(buffer, _)| buffer.as_raw() as usize,
            |(buffer, _)| {
                // SAFETY: live D3D12 buffer resource.
                usize::try_from(unsafe { buffer.GetDesc() }.Width).unwrap_or(usize::MAX)
            },
        );
        for hold in gpu_holds {
            retire(hold);
        }
        drop(seen);
        drop(ops);
        drop(shows);
        let slots = crate::texevents::slots_showing_batch(&handles);
        crate::mips::remade(slots.len() as u64);
        for slot in slots {
            crate::descriptor::remake(slot, crate::descriptor::host::By::Drain);
        }
    }

    /// Ahead of submission `number`'s lists: the uploads of
    /// `crate::texevents` into title texture objects' host copies (the
    /// video planes). One list takes each texture from the layouts the
    /// lists submitted so far left it in to the copy destination layout
    /// where those do not hold a copy's write (`crate::barriers::bracket`),
    /// copies every upload in event order, and takes it back.
    fn object_send(&self, number: u64, coalesce: Option<&mut PreludeSends>) {
        let _zone = larp_tracy::zone!("object_send");
        let uploads = crate::texevents::take_objects();
        if uploads.is_empty() {
            return;
        }
        self.graphics_send(crate::queues::SEND_OBJECT_TEXTURES, |t| uploads.iter().any(|u| t.textures.contains_key(&(std::sync::Arc::as_ptr(&u.host) as usize))));
        // Each texture is taken once to the copy layout and once out of it.
        let mut seen = FastSet::default();
        let mut to_copy = Vec::new();
        let mut back = Vec::new();
        for u in &uploads {
            if !seen.insert(std::sync::Arc::as_ptr(&u.host) as usize) {
                continue;
            }
            crate::barriers::append_bracket(&u.host, crate::barriers::ACCESS_COPY_DEST, &mut to_copy, &mut back);
        }
        let coalesce = coalesce.filter(|_| {
            crate::barriers::can_prepend_upload(&back, crate::barriers::scoped_barriers())
        });
        let ahead = coalesce.is_none();
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list for the texture events' uploads into texture objects"));
        };
        crate::cardzones::layer(&list, ahead, "layer: uploads into texture objects");
        // SAFETY: the list's last submission finished; live textures and
        // upload buffers (retired below, held until then), footprints
        // inside them.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                crate::barriers::record_textures(&list, &to_copy);
                for u in &uploads {
                    for &(subresource, footprint) in &u.copies {
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&u.host.texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                        };
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&u.buffer),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                }
                crate::barriers::record_textures(&list, &back);
                if !ahead {
                    // Subresources already in a COPY_DEST-compatible layout
                    // (COMMON / DIRECT_QUEUE_COMMON / COPY_DEST) are skipped by
                    // `barriers::bracket`. In a standalone ExecuteCommandLists
                    // the submit boundary synced those writes; in a coalesced
                    // batch, emit an explicit global enhanced barrier so
                    // subsequent lists in the same batch observe the copies.
                    if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
                        let global = D3D12_GLOBAL_BARRIER {
                            SyncBefore: D3D12_BARRIER_SYNC_COPY,
                            SyncAfter: D3D12_BARRIER_SYNC_ALL,
                            AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                            AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                        };
                        let group = D3D12_BARRIER_GROUP {
                            Type: D3D12_BARRIER_TYPE_GLOBAL,
                            NumBarriers: 1,
                            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
                        };
                        list7.Barrier(&[group]);
                    }
                }
                crate::cardzones::layer_close(&list);
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    list.Close()?;
                    if let Some(batch) = coalesce {
                        batch.push(list.cast()?);
                    } else {
                        crate::residency::execute(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
                    }
                    Ok(())
                })?;
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("the texture events' uploads into texture objects could not be sent ({e})"));
        }
        if ahead {
            self.card_sent(crate::queues::GRAPHICS);
        } else {
            crate::cardzones::layer_prepend(&list, crate::queues::GRAPHICS);
        }
        keep_small(number, (lease, list), Vec::new());
        // Until this submission has finished (it is counted started).
        for u in uploads {
            retire(u.buffer);
            retire(u.host);
        }
    }

    /// Lists of ours just went to host queue `queue`: the clock's signal
    /// goes behind them, and that queue's idle stretch, if one was under
    /// way, ends here, with the card's if the other queue was idle too
    /// ([`CARD_CLOCK_US`]).
    fn card_sent(&self, queue: usize) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let _host = crate::submitzones::within(crate::submitzones::Kind::Host);
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.sent[queue] += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queues[queue].Signal(&clock.fences[queue], state.sent[queue]) };
        if state.idle[queue].take().is_some() {
            if let Some((since, worked_then)) = state.none.take() {
                CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
                CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
            }
            clock_both(&mut state);
        }
        drop(state);
        clock.sent[queue].notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: off; the compare pass could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        let source = CARD_COMPARE_WIDE;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        let compiled = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = compiled {
            if let Some(errors) = errors {
                let text = unsafe {
                    std::slice::from_raw_parts(
                        errors.GetBufferPointer().cast::<u8>(),
                        errors.GetBufferSize(),
                    )
                };
                tracing::warn!("card compare: its shader did not compile: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = || self.own_pair().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(Pool::ReadBack, RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        let root = card_compare_root_signature(&self.device)?;
        // SAFETY: the blob's own bytes.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
                taken: 0,
                out: 0,
                inflight: if inflight_fetch() { self.make_card_inflight(RESULTS) } else { None },
            })
        }
    }

    /// [`CardInflight`] for `results` bytes of the compare's results; `None`
    /// (and the old fetch) if the shader or the memory cannot be had.
    fn make_card_inflight(&self, results: u64) -> Option<CardInflight> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let made = (|| -> windows::core::Result<CardInflight> {
            let mut code: Option<ID3DBlob> = None;
            // SAFETY: the source and names live through the call; the out
            // pointer is ours.
            unsafe {
                D3DCompile(
                    CARD_FETCH.as_ptr().cast(),
                    CARD_FETCH.len(),
                    windows::core::s!("card fetch in flight"),
                    None,
                    None,
                    windows::core::s!("main"),
                    windows::core::s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    None,
                )?;
            }
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let slots = inflight_slots(INFLIGHT_FETCH_BYTES);
            let (table, table_data) =
                self.shared_buffer(Pool::ReadBack, 4 + results).ok_or_else(windows::core::Error::empty)?;
            name(&table, || "card fetch in flight: tickets".into());
            let fetched_bytes = u64::from(slots) * INFLIGHT_SLOT;
            let (fetched, fetched_data) =
                self.shared_buffer(Pool::ReadBack, fetched_bytes).ok_or_else(windows::core::Error::empty)?;
            name(&fetched, || "card fetch in flight: pieces".into());
            // SAFETY: the mapping holds the counter; nothing of ours ran
            // on the card with it yet.
            unsafe { table_data.cast::<u32>().write_volatile(0) };
            let root = card_fetch_root_signature(&self.device)?;
            // SAFETY: the blob's own bytes.
            unsafe {
                let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
                let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })?;
                Ok(CardInflight {
                    root,
                    pso,
                    table: (table, table_data as usize, 4 + results),
                    fetched: (fetched, fetched_data as usize, slots),
                    landed: 0,
                    brought: Vec::new(),
                })
            }
        })();
        match made {
            Ok(inflight) => {
                tracing::debug!(
                    slots = inflight.fetched.2,
                    "card copies' pieces: flagged ones are fetched inside their flights"
                );
                Some(inflight)
            }
            Err(e) => {
                tracing::warn!(error = %e, "card copies' pieces: no fetch inside flights; they are fetched after their flight lands");
                None
            }
        }
    }

    /// Flushes any coalesced pre-submission helper lists onto `GRAPHICS` in a
    /// single `ExecuteCommandLists` batch (used when `card_before` needs to
    /// submit under `QUEUE_ORDER` behind earlier sends).
    fn flush_prelude_sends(&self, prelude: &mut PreludeSends) {
        if prelude.is_empty() {
            return;
        }
        if prelude.heap_scatter.is_some() {
            self.behind_copies(crate::queues::GRAPHICS);
        }
        crate::cardzones::layers_flush_prepended(self, crate::queues::GRAPHICS);
        crate::submitzones::host(|| {
            // SAFETY: closed lists and our graphics queue.
            unsafe { crate::residency::execute(&self.queues[crate::queues::GRAPHICS], &prelude.lists) };
        });
        prelude.lists.clear();
        self.card_sent(crate::queues::GRAPHICS);
        prelude.finish(self);
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`late`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `crate::shadow`'s notes on the relay).
    fn card_before(
        &self,
        back: &[Declared],
        copies: Vec<CardCopy>,
        flown: bool,
        tail: Option<&SubmissionTail<'_>>,
        coalesce: Option<&mut PreludeSends>,
    ) -> Option<CardPlan> {
        let _zone = larp_tracy::zone!("card_before: copies in the card's memory up");
        use std::sync::Arc;
        // The ranges this submission's shaders may write, per copy in card memory.
        let declared: Vec<Declared> =
            back.iter().filter(|(s, _)| s.carded()).map(|(s, r)| (s.clone(), r.clone())).collect();
        // The compute flights in the air the sends below go behind
        // ([`Host::graphics_send`]): the newest, and the host copies they
        // name (`None`: one of them is not known). Taken before the order of
        // the queue is held, which the line's lock must not be taken under.
        let air = self
            .flights(crate::queues::COMPUTE, 0, |flights, waited| {
                let live: Vec<_> = flights.iter().filter(|f| f.0 > waited).collect();
                let latest = live.last()?.0;
                let mut named: Option<FastSet<usize>> = Some(FastSet::default());
                for (_, t) in &live {
                    match (t, named.as_mut()) {
                        (Some(t), Some(n)) => n.extend(
                            t.held.iter().chain(t.reads.keys()).chain(t.writes.keys()).chain(t.steps.keys()).chain(t.card.iter()).copied(),
                        ),
                        _ => named = None,
                    }
                }
                Some((latest, named))
            })
            .flatten();
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = late().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let mut dirty = crate::shadow::card_dirty(sent_as);
        if declared.is_empty() && dirty.is_empty() && copies.is_empty() {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for (shadow, _) in &declared {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(Pool::Copies, crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        // The sends below behind the compute flights in the air, and
        // marked for the compute queue's lists ([`Host::sends_signal`]).
        if !dirty.is_empty() || !copies.is_empty() {
            self.sends_made.store(true, Ordering::Relaxed);
        }
        if let Some((latest, named)) = &air
            && (!dirty.is_empty() || !copies.is_empty())
        {
            let key = |s: &Arc<crate::shadow::Shadow>| Arc::as_ptr(s) as usize;
            let touches = named.as_ref().is_none_or(|n| {
                dirty.iter().map(|(s, _)| key(s)).any(|k| n.contains(&k))
                    || copies.iter().any(|c| n.contains(&key(&c.src)) || n.contains(&key(&c.dst)))
            });
            let why = if touches { crate::queues::WHY_SEND } else { crate::queues::WHY_UNTOLD };
            if self.order(crate::queues::GRAPHICS, *latest, why) && !touches {
                crate::queues::untold_send(crate::queues::SEND_COPIES);
            }
        }
        // A copy between host copies may write or read a buffer the copy
        // queue was sent bytes for (a taken buffer's copy, a buffer
        // object's): the graphics queue, which runs them, goes behind
        // those first, as the submission's lists do.
        if !copies.is_empty() {
            self.behind_copies(crate::queues::GRAPHICS);
        }
        if (!dirty.is_empty() || !copies.is_empty())
            && let Some(prelude) = coalesce
        {
            self.flush_prelude_sends(prelude);
        }
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        // When both `dirty` and `copies` are non-empty and touch completely
        // disjoint buffers, record `copies` in the same command list as `dirty`
        // (saving a command-list Reset/Close and an ExecuteCommandLists call).
        // When any buffer overlaps, keep `copies` in its own ExecuteCommandLists
        // so D3D12 implicit decay returns every buffer to `COMMON` between them.
        let merge_copies = if !dirty.is_empty() && !copies.is_empty() {
            let dirty_keys: Vec<usize> = dirty.iter().map(|(s, _)| Arc::as_ptr(s) as usize).collect();
            let copy_keys: Vec<(usize, usize)> =
                copies.iter().map(|c| (Arc::as_ptr(&c.src) as usize, Arc::as_ptr(&c.dst) as usize)).collect();
            shadow_sets_disjoint(&dirty_keys, &copy_keys)
        } else {
            false
        };
        if !dirty.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.own_pair()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        allocator.Reset()?;
                        list.Reset(allocator, None)
                    })?;
                    crate::cardzones::layer(list, true, "layer: card copies brought up to date");
                    let record_uploads = |shadow: &crate::shadow::Shadow, staging: &ID3D12Resource, ranges: &[(usize, usize)]| {
                        for &(a, b) in ranges {
                            list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                            crate::shadow::CARD_STATS[0].fetch_add((b - a) as u64, Ordering::Relaxed);
                        }
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                    };
                    // All copies first, then one barrier, then all passes.
                    let mut barriers = Vec::new();
                    for (shadow, ranges) in &dirty {
                        let Some((staging, before, _)) = shadow.card_sides() else {
                            continue;
                        };
                        record_uploads(shadow, staging, ranges);
                        if before.is_some() && !ranges.is_empty() {
                            barriers.push(transition(
                                &shadow.buffer,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            ));
                        }
                    }
                    if !barriers.is_empty() {
                        list.ResourceBarrier(&barriers);
                    }
                    let mut hash_bound = false;
                    for (shadow, ranges) in &dirty {
                        let Some((_, before, size)) = shadow.card_sides() else {
                            continue;
                        };
                        let Some(before) = before else {
                            continue;
                        };
                        let is_whole = whole.iter().any(|s| Arc::ptr_eq(s, shadow));
                        if !is_whole && ranges.is_empty() {
                            continue;
                        }
                        // No twin (it cost the card the copy's size again,
                        // 399 MB in one run): `before` holds a 128-bit hash
                        // of each 64 KiB piece. The pieces just sent up are
                        // hashed again, all of them the first time; the
                        // compare after the lists hashes the declared
                        // pieces and flags those whose hash is another.
                        if !hash_bound {
                            list.SetComputeRootSignature(&work.root);
                            list.SetPipelineState(&work.pso);
                            list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                            hash_bound = true;
                        }
                        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        if is_whole {
                            let run = shadow.card_run(0, usize::MAX);
                            CARD_PASSES[0].fetch_add(1, Ordering::Relaxed);
                            CARD_PASSES[1].fetch_add(u64::from(run.pieces), Ordering::Relaxed);
                            let constants = [run.first, run.skew, size as u32, run.pieces, 0, 0];
                            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                            list.Dispatch(run.pieces, 1, 1);
                        } else {
                            let mut total_pieces = 0u64;
                            for &(a, b) in ranges {
                                let run = shadow.card_run(a, b);
                                total_pieces += u64::from(run.pieces);
                                let constants = [run.first, run.skew, size as u32, run.pieces, 0, 0];
                                list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                                list.Dispatch(run.pieces, 1, 1);
                            }
                            CARD_PASSES[0].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                            CARD_PASSES[1].fetch_add(total_pieces, Ordering::Relaxed);
                        }
                    }
                    if merge_copies {
                        for c in &copies {
                            list.CopyBufferRegion(&c.dst.buffer, c.to, &c.src.buffer, c.from, c.len);
                        }
                    }
                    crate::cardzones::layer_close(list);
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        list.Close()?;
                        crate::residency::execute(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
                        Ok(())
                    })?;
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            self.card_sent(crate::queues::GRAPHICS);
            used.push((false, sync));
        }
        // Behind the send-up, in a list of their own when not merged above (every
        // buffer starts it in the common state and is in one state there: a copy's
        // source, or its destination): the copies between host copies, behind the
        // flights' shader writes (the graphics queue's by its order, the compute
        // queue's by the wait above), ahead of the submission's lists.
        if !copies.is_empty() && !merge_copies {
            let Some(sync) = work.sync.pop().or_else(|| self.own_pair()) else {
                fail(format_args!("no host list for copies between host copies on the card"));
            };
            let (allocator, list) = &sync;
            // SAFETY: as for the send-up's list; the ranges lie in the
            // buffers (checked when they were planned).
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        allocator.Reset()?;
                        list.Reset(allocator, None)
                    })?;
                    crate::cardzones::layer(list, true, "layer: copies between card copies");
                    for c in &copies {
                        list.CopyBufferRegion(&c.dst.buffer, c.to, &c.src.buffer, c.from, c.len);
                    }
                    crate::cardzones::layer_close(list);
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        list.Close()?;
                        crate::residency::execute(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
                        Ok(())
                    })?;
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("copies between host copies on the card could not be sent ({e})"));
            }
            self.card_sent(crate::queues::GRAPHICS);
            used.push((false, sync));
        }
        // The copies' buffers live until the flight lands.
        let held: Vec<Arc<crate::shadow::Shadow>> = copies.into_iter().flat_map(|c| [c.src, c.dst]).collect();
        drop(order);
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).chain(held).collect(),
            lists: used,
            sent_as,
            inflight: false,
            inflight_landed: 0,
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air.
        let mut compares = CardCompares::new(work.taken, work.differs.2);
        for (shadow, mut ranges) in declared {
            join_ranges(&mut ranges, []);
            let owner = plan.ranges.len();
            let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            for (from, to) in ranges {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let at = compares.add(owner, &span, twin);
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    span,
                    at: at.unwrap_or(0),
                    compared: at.is_some(),
                });
            }
        }
        work.taken = compares.next;
        if !compares.runs.is_empty() {
            let check = new_tail_list_if_needed(tail.is_some(), || {
                work.check.pop().or_else(|| self.own_pair()).unwrap_or_else(|| {
                    fail(format_args!("no host list for the compare of host copies in the card's memory"))
                })
            });
            let list = tail.map(SubmissionTail::list).or_else(|| check.as_ref().map(|(_, list)| list))
                .expect("an existing or new tail list");
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<Option<ID3D12CommandList>> {
                    if let Some((allocator, _)) = &check {
                        allocator.Reset()?;
                        list.Reset(allocator, None)?;
                    }
                    const NAME: &str = "layer: compare of card copies";
                    if let Some(tail) = tail {
                        tail.mark(NAME);
                    } else {
                        crate::cardzones::layer(list, false, NAME);
                    }
                    // Only shadow buffers are writable by the title. The
                    // private hashes were updated in a separate submission.
                    order_uav_inputs(list, compares.runs.iter().map(|run| &plan.ranges[run.owner].shadow.buffer));
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for run in &compares.runs {
                        let shadow = &plan.ranges[run.owner].shadow;
                        let Some((_, Some(before), size)) = shadow.card_sides() else {
                            continue;
                        };
                        let [first, skew, size, pieces, out_at] = run.constants(size);
                        let constants = [first, skew, size, pieces, out_at, if flown { 2 } else { 1 }];
                        list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        list.Dispatch(pieces, 1, 1);
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    // The fetch inside the flight (`inflight_fetch`): behind
                    // every compare of the list, the pieces they flagged go
                    // to slots in the PC's memory.
                    if flown && let Some(inflight) = &work.inflight {
                        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                    // SAFETY: borrows `work.differs.0` for the barrier call only.
                                    pResource: std::mem::ManuallyDrop::new(std::mem::transmute_copy(&work.differs.0)),
                                }),
                            },
                        }]);
                        list.SetComputeRootSignature(&inflight.root);
                        list.SetPipelineState(&inflight.pso);
                        list.SetComputeRootUnorderedAccessView(2, work.differs.0.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(3, inflight.table.0.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(4, inflight.fetched.0.GetGPUVirtualAddress());
                        let mut every = true;
                        for run in &compares.runs {
                            let shadow = &plan.ranges[run.owner].shadow;
                            let Some((_, Some(_), size)) = shadow.card_sides() else {
                                every = false;
                                continue;
                            };
                            let [first, skew, size, pieces, out_at] = run.constants(size);
                            let groups = pieces;
                            let constants = [first, skew, size, pieces, out_at, inflight.landed, inflight.fetched.2, groups];
                            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                            list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                            list.Dispatch(groups, 1, 1);
                        }
                        plan.inflight = every;
                        plan.inflight_landed = inflight.landed;
                    }
                    if let Some(tail) = tail {
                        tail.finish_mark();
                    } else {
                        crate::cardzones::layer_close(list);
                        list.Close()?;
                        return list.cast().map(Some);
                    }
                    Ok(None)
                })()
            };
            match recorded {
                Ok(list) => plan.check = list,
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            if let Some(check) = check {
                plan.lists.push((true, check));
            }
        }
        work.out += 1;
        Some(plan)
    }

    /// With [`late`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !late() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let list = self.own_pair()?;
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                fence,
                event,
                sent: 0,
                buffer: None,
            })
        }
    }

    /// Copies subresources of `texture` (in a state a copy reads, with no
    /// move) into a read-back buffer at their footprints (`parts`, offsets
    /// from the buffer's start; `total` its bytes), on the graphics queue
    /// behind everything sent to it so far, with a list, a fence and an
    /// event of the layer's own (one such read at a time), and waits for it:
    /// the buffer's bytes. The layer's fences and submission numbers are
    /// not touched; the card's clock hears of the list as of any of ours.
    /// For `crate::mips::level_image`, on the thread that asks.
    pub(crate) fn read_now(
        &self,
        texture: &ID3D12Resource,
        parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
        total: u64,
    ) -> Option<Vec<u8>> {
        struct Own {
            list: Prelude,
            fence: ID3D12Fence,
            event: HANDLE,
            sent: u64,
        }
        // SAFETY: D3D12 objects and an event handle, used under the lock.
        unsafe impl Send for Own {}
        static OWN: Mutex<Option<Own>> = Mutex::new(None);
        let _zone = larp_tracy::zone!("mips: a level read back");
        let mut own = OWN.lock().unwrap_or_else(|e| e.into_inner());
        if own.is_none() {
            let list = self.own_pair()?;
            // SAFETY: plain objects of our own.
            *own = unsafe {
                let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Own { list, fence, event, sent: 0 })
            };
        }
        let o = own.as_mut()?;
        let buffer = self.read_back_buffer(Pool::ReadBack, total)?;
        o.sent += 1;
        let ((allocator, list), fence, event, sent) = (&o.list, &o.fence, o.event, o.sent);
        // SAFETY: the list's last run was waited for under this lock; a live
        // texture and buffer, footprints inside the buffer, subresources of
        // the texture; the fence and the event are ours.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                allocator.Reset()?;
                list.Reset(allocator, None)?;
                for (sub, footprint) in parts {
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&buffer),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: *sub },
                    };
                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
                list.Close()?;
                let graphics = &self.queues[crate::queues::GRAPHICS];
                crate::residency::execute(graphics, &[Some(list.cast::<ID3D12CommandList>()?)]);
                graphics.Signal(fence, sent)?;
                self.card_sent(crate::queues::GRAPHICS);
                fence.SetEventOnCompletion(sent, event)?;
                let _waiting = larp_tracy::zone!("wait: the card (a level read back)");
                wait_card(event, "a mip level read back");
                Ok(())
            })()
        };
        if let Err(e) = ran {
            tracing::warn!(error = %e, "mips: a level could not be read back from the card");
            return None;
        }
        let mut data = std::ptr::null_mut();
        let read = D3D12_RANGE { Begin: 0, End: total as usize };
        let written = D3D12_RANGE::default();
        // SAFETY: a read-back buffer of `total` bytes the card has written
        // and finished with; mapped for reading, copied, unmapped with
        // nothing written.
        unsafe {
            buffer.Map(0, Some(&raw const read), Some(&mut data)).ok()?;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), total as usize).to_vec();
            buffer.Unmap(0, Some(&raw const written));
            Some(bytes)
        }
    }

    /// [`late`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up.
    ///
    /// With [`inflight_fetch`] the pieces are first looked for where the
    /// flights' own compare lists put them ([`Host::relay_card_inflight`]);
    /// only a landing that cannot take them from there fetches, as here.
    fn relay_card_back(&self, plans: &[&CardPlan], fetch: &mut Option<RelayFetch>) {
        let _zone = larp_tracy::zone!("relay: card copies back");
        if inflight_fetch() {
            let landed = self.relay_card_inflight(plans);
            inflight_tickets_landed(plans);
            if landed {
                return;
            }
        }
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let Some((differs, dwords)) = differs {
            // SAFETY: the mapping of the results. The compares of these
            // plans have run, and their dwords are given to no other plan
            // before these are done with (`card_done`).
            let differs = unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) };
            let mut seen = std::collections::HashSet::new();
            for plan in plans {
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .flat_map(|r| {
                        (0..r.span.pieces).map(move |p| {
                            let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| d != 0);
                            (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, flagged)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in &plan.ranges {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        if !fetched.contains(&(copy, r.span.first + p)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && seen.insert((copy, lo, hi)) {
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if pieces.is_empty() {
            if inflight_fetch() {
                // The next merge may be of a flight in the air now, with
                // bytes from when it ran: only sends up to these plans' are
                // older than it.
                if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
                    crate::shadow::relay_fetched(last);
                }
                return;
            }
            // Nothing to fetch: every send so far is older than the next fetch.
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
            return;
        }
        if inflight_fetch() {
            INFLIGHT_STATS[3].fetch_add(1, Ordering::Relaxed);
        }
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(Pool::ReadBack, size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let waiting = std::time::Instant::now();
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in &pieces {
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                // In the order of the graphics queue, where every send
                // goes: the sends of title bytes so far are ahead of this
                // fetch, every later one behind it. Behind the compute
                // queue's work sent so far too: the copies it reads may be
                // written there; and the compute queue's lists sent after it
                // go behind it ([`Host::behind_fetch`]), so it never reads
                // a piece a later flight is writing.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                let graphics = &self.queues[crate::queues::GRAPHICS];
                self.order(
                    crate::queues::GRAPHICS,
                    self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire),
                    crate::queues::WHY_SEND,
                );
                crate::residency::execute(graphics, &lists);
                graphics.Signal(&fence, sent)?;
                {
                    let mut mark = RELAY_FETCH.lock().unwrap_or_else(|e| e.into_inner());
                    let told = mark.as_ref().map_or(0, |m| m.told);
                    *mark = Some(FetchMark { fence: fence.clone(), value: sent, told });
                }
                let after = *order;
                drop(order);
                self.card_sent(crate::queues::GRAPHICS);
                fence.SetEventOnCompletion(sent, event)?;
                let waiting = larp_tracy::zone!("wait: the card (card copies fetched)");
                wait_card(event, "card copies fetched");
                drop(waiting);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})")),
        };
        // This fetch may bring bytes of flights in the air now: their own
        // slots are older than what it puts in the CPU's side there
        // (`relay_card_inflight`). Sends up to `after` are numbered, and the
        // submission numbered `after` may not have its lists on the queue
        // yet; every one before it has (the submission lock).
        if inflight_fetch()
            && after > 1
            && let Some(inflight) = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|w| w.inflight.as_mut())
        {
            inflight.brought.extend(pieces.iter().map(|(shadow, lo, hi, _)| (shadow.clone(), *lo, *hi, after - 1)));
        }
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        // The pieces' guards opened together, copy by copy, before any is
        // put back.
        for chunk in pieces.chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
            chunk[0].0.opening(chunk.iter().map(|(_, lo, hi, _)| (*lo, *hi - *lo)));
        }
        let mut title = Vec::new();
        let mut written = 0;
        for (shadow, lo, hi, at) in &pieces {
            // SAFETY: the mapping of the fetched bytes, `total` of them;
            // the copy into it has run.
            let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
            let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
            written += merged;
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        // Sends up to `after` are of no use to any later merge; with the
        // fetch inside flights only those up to these plans' are
        // (`fallback_fetched_mark`).
        let landed = plans.iter().map(|p| p.sent_as).max();
        crate::shadow::relay_fetched(fallback_fetched_mark(inflight_fetch(), after, landed));
    }

    /// [`Host::relay_card_back`] with [`inflight_fetch`]: the pieces these
    /// plans' compares flagged are taken from the slots their own compare
    /// lists copied them to ([`CARD_FETCH`]) and merged, plan by plan in the
    /// line's order, with no list or wait of ours. `false` (nothing merged)
    /// if any plan cannot land so; the caller then lands them all the old
    /// way, as without the switch.
    ///
    /// The merge's "fetched after" (`Shadow::card_merge_relay`) is the
    /// plan's own `sent_as`. `QUEUE_ORDER` is raised only in
    /// `Host::card_before`, under the submission lock, and that lock is held
    /// until the submission's lists and its compare's list are on the queue
    /// behind its sync list: so when the compare's list ran, the card had
    /// received exactly the sends 1..=`sent_as` of title bytes and no later
    /// one, which is what the merge's skip of later sends asks. (The old
    /// fetch, by contrast, ran whenever it reached the queue, and took the
    /// count at its own ExecuteCommandLists.)
    ///
    /// When a landing goes the old way instead, all of it does: a fetch the
    /// old way brings the card's bytes as they are now, newer than the slots
    /// of plans in the air then, and merging an older slot after it would
    /// put a flight's bytes back over a later flight's. For the same reason
    /// the bytes such a fetch brought (`CardInflight::brought`) are left
    /// out of the slots of flights whose lists were on the queue ahead of
    /// it: the CPU's side holds what the card held after them there. The
    /// rest of their slots is merged, newer than anything merged there
    /// before. (Left out whole, a flight sent before such a fetch would have
    /// had to land the old way, its fetch taking a later count still: one
    /// overflow kept every landing on the old way while flights were in
    /// the air.) Plans land in the line's order, each plan's slot as it was
    /// right behind its own lists, so every merge here is of bytes at least
    /// as new as the CPU's side holds.
    ///
    /// shortcut: all or nothing per landing, and a plan whose pieces overflow
    /// the slots lands the old way for all its pieces, not only the ones
    /// left out.
    fn relay_card_inflight(&self, plans: &[&CardPlan]) -> bool {
        let _zone = larp_tracy::zone!("relay: card copies fetched in flight");
        use std::sync::Arc;
        type Piece = (Arc<crate::shadow::Shadow>, usize, usize, usize, u64);
        let mut pieces: Vec<Piece> = Vec::new();
        {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let Some(work) = work.as_ref() else {
                return false;
            };
            let Some(inflight) = &work.inflight else {
                return false;
            };
            let dwords = (work.differs.2 / 4) as usize;
            // SAFETY: the mappings of the results and the tickets. The
            // compares and fetches of these plans have run, and their dwords
            // are given to no other plan before these are done with
            // (`card_done`).
            let (differs, table) = unsafe {
                (
                    std::slice::from_raw_parts(work.differs.1 as *const u32, dwords),
                    std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords),
                )
            };
            let slots = inflight.fetched.2;
            for plan in plans {
                if plan.ranges.is_empty() {
                    continue;
                }
                if !plan.inflight || plan.ranges.iter().any(|r| !r.compared) {
                    return false;
                }
                // Pieces (copy, number) the compare flagged, with their ticket.
                let mut tickets: std::collections::HashMap<(usize, u32), u32> = std::collections::HashMap::new();
                let mut flags: Vec<(usize, u32, bool)> = Vec::new();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let at = (r.at + p) as usize;
                        let (Some(&flag), Some(&entry)) = (differs.get(at), table.get(at)) else {
                            return false;
                        };
                        if flag != 0 {
                            if entry == INFLIGHT_NONE {
                                return false;
                            }
                            if !inflight_gets_slot(entry, plan.inflight_landed, slots) {
                                INFLIGHT_STATS[2].fetch_add(1, Ordering::Relaxed);
                                return false;
                            }
                            tickets.insert((copy, r.span.first + p), entry);
                        }
                        flags.push((copy, r.span.first + p, flag != 0));
                    }
                }
                let fetched = flagged_pieces(&flags);
                let mut seen = std::collections::HashSet::new();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let piece = r.span.first + p;
                        if !fetched.contains(&(copy, piece)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo >= hi || !seen.insert((copy, lo, hi)) {
                            continue;
                        }
                        let from = inflight_piece_from(&r.span, p);
                        let Some(&k) = tickets.get(&(copy, piece)) else {
                            return false;
                        };
                        if lo < from || (hi - from) as u64 > INFLIGHT_SLOT {
                            return false;
                        }
                        let slot = inflight.fetched.1 + (k % slots) as usize * INFLIGHT_SLOT as usize;
                        // Bytes a fetch the old way brought after this flight ran.
                        let newer: Vec<(usize, usize)> = inflight
                            .brought
                            .iter()
                            .filter(|b| b.3 >= plan.sent_as && Arc::ptr_eq(&b.0, &r.shadow) && b.1 < hi && b.2 > lo)
                            .map(|b| (b.1, b.2))
                            .collect();
                        for (a, b) in crate::shadow::outside(lo, hi, newer) {
                            pieces.push((r.shadow.clone(), a, b, slot + (a - from), plan.sent_as));
                        }
                    }
                }
            }
        }
        // Outside the lock: no slot of these plans is written over before
        // their tickets are landed (`inflight_tickets_landed`, after this).
        let mut title = Vec::new();
        let (mut written, mut bytes) = (0, 0u64);
        for (shadow, lo, hi, at, after) in &pieces {
            // SAFETY: inside the mapping of the slots (checked above); the
            // copy into it ran in the plan's flight, which the card has run.
            let gpu = unsafe { std::slice::from_raw_parts(*at as *const u8, hi - lo) };
            written += shadow.card_merge_relay(*lo, gpu, *after, &mut title);
            bytes += (hi - lo) as u64;
        }
        for plan in plans {
            for r in &plan.ranges {
                crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
            }
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        INFLIGHT_STATS[0].fetch_add(pieces.len() as u64, Ordering::Relaxed);
        INFLIGHT_STATS[1].fetch_add(bytes, Ordering::Relaxed);
        // The next merge is of a later plan, or a fetch the old way sent now.
        if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
            crate::shadow::relay_fetched(last);
        }
        true
    }

    /// [`late`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let _zone = larp_tracy::zone!("relay: land flights");
        let landing = std::time::Instant::now();
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayLand);
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    // A removed device's fences read as reached (vkd3d-proton
                    // with its fault report and breadcrumbs off), so these are
                    // every flight the line held, the ones the card finished
                    // before the fault among them: which one it stood in is
                    // not known here, so all are named. (With the fault
                    // report on, fences stay blocked and the wait for the
                    // first unfinished flight names it, [`wait_card`].)
                    say_flights(&flights, "landing at the removal", 3, true);
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<&CardPlan> = flights.iter().filter_map(|f| f.card.as_ref()).collect();
                self.relay_card_back(&plans, fetch);
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                relay_hand_back(&back);
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    release(flight);
                }
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        let mut last = 0;
        let mut landed = Vec::new();
        for item in items {
            match item {
                Late::Run(mut flight) => {
                    last = flight.number;
                    for (run, &i) in flight.order.iter().enumerate() {
                        crate::cardzones::layers_landed(&mut flight.layers, run, flight.sent_at);
                        read_backs(flight.lists[i].host());
                        crate::cardzones::landed(flight.queue, flight.lists[i].host(), flight.sent_at);
                    }
                    crate::cardzones::layers_landed(&mut flight.layers, usize::MAX, flight.sent_at);
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    landed.push((flight.lists, flight.order));
                }
                Late::Write(at, what, bytes, _) => what.write(at as *mut u8, bytes),
                Late::Signal(fence, value) => crate::fence::set(fence.as_this(), value),
            }
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            presents_landed(last);
        }
        self.log_messages();
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                by_copy,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                ..
            } = &mut *line;
            if !landed.is_empty() {
                let at = std::time::Instant::now();
                kept.extend(landed.into_iter().map(|(lists, order)| (at, lists, order)));
                let waiting: usize = kept.iter().map(|(_, lists, _)| lists.len()).sum();
                LAND_STATS[0].fetch_max(waiting as u64, Ordering::Relaxed);
            }
            in_hand.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            by_copy.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            let mut copy_ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    for (shadow, r) in &flight.back {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.extend(r.iter().copied());
                        copy_ranges.extend(r.iter().map(|&(a, b)| (owner, a, b)));
                    }
                    ranges.extend(flight.backs.iter().copied());
                    copy_ranges.extend(flight.backs.iter().map(|&(a, b)| (0, a, b)));
                    for (owner, a, b) in closed_in_line(&flight.closed) {
                        ranges.push((a, b));
                        copy_ranges.push((owner, a, b));
                    }
                }
            }
            join_ranges(written, ranges);
            join_copy_ranges(by_copy, copy_ranges);
            in_air_changed(written, by_copy);
            *settling = false;
            // What queues hold is looked at by the helper thread (it takes
            // locks a waiter may hold); the landed lists are reset by the
            // lander ([`lander`]), which this landing's notice wakes: not
            // here, where every settle waits for the landing to end.
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
        // Only now, with no lock held and the waiters woken: the drops need
        // neither the line's lock nor the submission lock, and no waiter
        // counts on these objects being gone when it wakes (a settle is for
        // title memory, a fence, a value or the count of lists in the air,
        // all set above; the card's budget figures are read, not waited on).
        if last > 0 {
            bury(last);
        }
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` holds the last values signalled on the queues' fences
    /// (the fetch goes to the graphics queue). `seen` holds the pieces
    /// fetched already since the card was last waited for (several
    /// submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut [u64; 2],
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        let _zone = larp_tracy::zone!("card copies back");
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        for (i, r) in plan.ranges.iter().enumerate() {
            for p in 0..r.span.pieces {
                if r.compared && differs[(r.at + p) as usize] == 0 {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched =
                    self.shared_buffer(Pool::ReadBack, size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    crate::residency::execute(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
                    self.card_sent(crate::queues::GRAPHICS);
                    let value = self.signal(submitted, crate::queues::GRAPHICS)?;
                    self.fences[crate::queues::GRAPHICS].SetEventOnCompletion(value, self.event)?;
                    let was_working = working(false);
                    wait_card(self.event, "a submission waited for at once");
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // The pieces' guards opened together, copy by copy, before
            // any is put back.
            for chunk in pieces.chunk_by(|a, b| a.0 == b.0) {
                plan.ranges[chunk[0].0].shadow.opening(chunk.iter().map(|&(_, lo, hi, _)| (lo, hi - lo)));
            }
            let mut title = Vec::new();
            for &(i, lo, hi, at) in &pieces {
                // SAFETY: the mapping of the fetched bytes, `total` of
                // them; the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                written[i] += merged;
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        let _ = self.submit(runs, false, false, crate::queues::GRAPHICS, [0; 2], false, None);
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// other queue has run what is signalled on its fence up to `value` (a
    /// value signalled already): a wait on the queue, unless it was told
    /// to wait for that much before. Counted for `why` (a `WHY_` place of
    /// `crate::queues`) if a wait was put on the queue. Taken under the
    /// lock of [`Host::waited`], so that whatever any thread sends to the
    /// queue after it returns is behind the wait.
    fn order(&self, queue: usize, value: u64, why: usize) -> bool {
        if value == 0 {
            return false;
        }
        let mut waited = self.waited.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a plain query.
        if value <= waited[queue] || unsafe { self.fences[crate::queues::other(queue)].GetCompletedValue() } >= value {
            return false;
        }
        // SAFETY: our queue and the other queue's fence, at a value whose
        // signal is on that queue.
        if let Err(e) = unsafe { self.queues[queue].Wait(&self.fences[crate::queues::other(queue)], value) } {
            fail(format_args!("a host queue could not be told to wait for the other ({e})"));
        }
        waited[queue] = value;
        crate::queues::waited(queue, why);
        crate::cardzones::behind(queue, crate::cardzones::WAIT_OTHER);
        // For the card's clock: the queue stands at this wait once what
        // was sent to it so far has run, until the other reaches `value`.
        if let Some(clock) = self.card_clock() {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let before = state.sent[queue];
            state.waits[queue].push_back((before, value));
            drop(state);
            clock.waits[queue].notify_one();
        }
        true
    }

    /// What host queue `queue`'s clock reads now, the clock its lists'
    /// timestamps are taken from, and its ticks a second.
    pub(crate) fn queue_clock(&self, queue: usize) -> Option<(u64, u64)> {
        let (mut card, mut ours) = (0, 0);
        // SAFETY: plain queries of our queue.
        unsafe {
            self.queues[queue].GetClockCalibration(&mut card, &mut ours).ok()?;
            Some((card, self.queues[queue].GetTimestampFrequency().ok()?))
        }
    }

    /// Signals host queue `queue`'s fence behind what was sent to it: the
    /// value (`submitted` is the submission lock's).
    fn signal(&self, submitted: &mut [u64; 2], queue: usize) -> windows::core::Result<u64> {
        submitted[queue] += 1;
        let value = submitted[queue];
        // SAFETY: our queue and its fence.
        unsafe { self.queues[queue].Signal(&self.fences[queue], value) }?;
        self.signalled[queue].store(value, Ordering::Release);
        Ok(value)
    }

    /// Sends a submission's `lists` to host queue `queue` and signals its
    /// fence behind them: the value. Counted as sent beside the other
    /// queue's work where that queue has work the card may still run that
    /// this one was not told to wait for (diagnostics).
    fn send_lists(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
    ) -> windows::core::Result<u64> {
        // (None where every list of the submission was left out: then only
        // the signal is sent.)
        if !lists.is_empty() {
            crate::cardzones::sending(self, queue);
            // SAFETY: closed lists and our queue.
            unsafe { crate::residency::execute(&self.queues[queue], lists) };
        }
        #[cfg(feature = "diagnostics")]
        {
            let other = crate::queues::other(queue);
            let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[queue];
            // SAFETY: a plain query.
            let done = unsafe { self.fences[other].GetCompletedValue() };
            crate::queues::sent(queue, self.signalled[other].load(Ordering::Acquire) > waited.max(done));
        }
        #[cfg(not(feature = "diagnostics"))]
        crate::queues::sent(queue, false);
        self.signal(submitted, queue)
    }

    /// [`Host::send_lists`] in groups: `lists` up to each of `ends` (places
    /// in `lists`, rising, each below its length) go to the queue with the
    /// fence signalled behind them, then the rest as `send_lists` sends
    /// them. The fence values behind the groups that `ends` closes, in
    /// order, and the value behind the last. A group's signal is reached
    /// once the card has run everything sent to the queue up to it: the
    /// mark from which a bottom-of-pipe write at the end of its last list
    /// counts ([`late_met`]).
    fn send_groups(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
        ends: &[usize],
    ) -> windows::core::Result<(Vec<u64>, u64)> {
        let actions = plan_group_actions(ends);
        let mut marks = Vec::with_capacity(ends.len());
        let mut start = 0;
        for action in actions {
            match action {
                GroupAction::ExecuteAndSignal(a, b) => {
                    crate::cardzones::sending(self, queue);
                    // SAFETY: closed lists and our queue.
                    unsafe { crate::residency::execute(&self.queues[queue], &lists[a..b]) };
                    marks.push(self.signal(submitted, queue)?);
                    crate::queues::marked(queue);
                    start = b;
                }
                GroupAction::ReusePreviousMark => {
                    let prev = *marks.last().expect("ReusePreviousMark follows a prior mark");
                    marks.push(prev);
                }
                GroupAction::SignalEmpty => {
                    marks.push(self.signal(submitted, queue)?);
                    crate::queues::marked(queue);
                }
            }
        }
        let last = self.send_lists(submitted, queue, &lists[start..])?;
        Ok((marks, last))
    }

    /// Whether host queue `of` still has work signalled above `floor` that
    /// the card has not completed, checked without taking the `waited` or line locks.
    fn has_flights(&self, of: usize, floor: u64) -> bool {
        let latest = self.signalled[of].load(Ordering::Acquire);
        if latest <= floor {
            return false;
        }
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        latest > floor.max(done)
    }

    /// The flights of host queue `of` the card may still be running whose
    /// fence value is above `floor`, oldest first, each with what it
    /// touches (`None`: not known), given to `f` under the line's lock,
    /// with the value of `of`'s fence the other queue was told to wait for
    /// so far ([`Host::order`]). `None` if there are none.
    fn flights<R>(&self, of: usize, floor: u64, f: impl FnOnce(&[(u64, Option<&Touch>)], u64) -> R) -> Option<R> {
        let latest = self.signalled[of].load(Ordering::Acquire);
        let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[crate::queues::other(of)];
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        let floor = floor.max(done);
        if latest <= floor {
            return None;
        }
        let line = line();
        let flights: Vec<(u64, Option<&Touch>)> = line
            .line
            .iter()
            .filter_map(|item| match item {
                Late::Run(flight) if flight.queue == of && flight.fence > floor => Some((flight.fence, flight.touch_ref())),
                _ => None,
            })
            .collect();
        if flights.is_empty() {
            return None;
        }
        Some(f(&flights, waited))
    }

    /// Before a send of the layer's to the graphics queue (title bytes,
    /// textures, tile mappings, copies on the card): behind every compute
    /// flight in the air, as what the title's shaders read through views
    /// picked from a heap is not tracked. Counted as a send if `touches`
    /// says a flight names what it writes, else as could not tell, by the
    /// send's `kind` (a `SEND_` place of `crate::queues`). The send is
    /// marked for the compute queue's lists ([`Host::sends_signal`]).
    fn graphics_send(&self, kind: usize, touches: impl Fn(&Touch) -> bool) {
        self.sends_made.store(true, Ordering::Relaxed);
        let decided = self.flights(crate::queues::COMPUTE, 0, |flights, waited| {
            let live = |fence| fence > waited;
            let latest = flights.iter().rev().find(|f| live(f.0))?.0;
            Some((latest, flights.iter().any(|(fence, t)| live(*fence) && t.is_none_or(&touches))))
        });
        if let Some(Some((latest, named))) = decided {
            let why = if named { crate::queues::WHY_SEND } else { crate::queues::WHY_UNTOLD };
            if self.order(crate::queues::GRAPHICS, latest, why) && !named {
                crate::queues::untold_send(kind);
            }
        }
    }

    /// After a submission's sends to the graphics queue (if it made any):
    /// the graphics queue's fence is signalled behind them, and the value is
    /// what every compute queue submission from here on goes behind
    /// ([`Host::compute_lists`]), whatever ran on the graphics queue after
    /// it.
    fn sends_signal(&self, submitted: &mut [u64; 2], late: bool) {
        if !self.sends_made.swap(false, Ordering::Relaxed) || !late {
            return;
        }
        match self.signal(submitted, crate::queues::GRAPHICS) {
            Ok(value) => self.sends_at.store(value, Ordering::Release),
            Err(e) => fail(format_args!("the sends to the graphics queue could not be followed by a signal ({e})")),
        }
    }

    pub(crate) fn tiles_after_copies(&self) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let setting = std::env::var("LARP_TILES_AFTER_COPIES").ok();
            new_tiles_after_copies(self.is_amd(), setting.as_deref())
        })
    }

    /// Tile mappings of reserved resources (`crate::sparse`, `crate::poolheap`)
    /// go to graphics ahead of the submission's lists: `send` puts them on
    /// the queue it is given. With `unmaps` (mappings taken out) the queue
    /// goes behind every copy-queue write sent so far and every compute
    /// flight ([`Host::behind_copies`], [`Host::graphics_send`]): a list
    /// that holds nothing of the tiles may still read or write them there.
    /// Even a new mapping can race a copy to another chunk of the same
    /// resource (D3D12 message 1047). Order these on AMD by default, with
    /// `LARP_TILES_AFTER_COPIES=0` or `1` overriding new mappings only.
    /// Under the submission lock, publish prior copies before the graphics
    /// wait. Only after the mapping can a later copy wait on its tile fence.
    /// Every compute submission goes behind the send ([`Host::sends_signal`]).
    pub(crate) fn tiles_send(&self, unmaps: bool, send: impl FnOnce(&ID3D12CommandQueue)) {
        if unmaps || self.tiles_after_copies() {
            self.behind_copies(crate::queues::GRAPHICS);
        }
        if unmaps {
            self.graphics_send(crate::queues::SEND_TILES, |_| false);
        } else {
            self.sends_made.store(true, Ordering::Relaxed);
        }
        crate::submitzones::host(|| send(&self.queues[crate::queues::GRAPHICS]));
    }

    /// A send updated tile mappings of the pieces' buffers on the graphics queue
    /// (`crate::sparse::send`, under the submission lock): a fence of
    /// their own is signalled behind them there, for the copy queue
    /// ([`Host::copies_behind_tiles`]). The queues' own fences are left to
    /// the submissions.
    pub(crate) fn geometry_tiles_sent(&self) {
        let value = self.tiles_sent.load(Ordering::Relaxed) + 1;
        // SAFETY: our queue and a fence of ours.
        if let Err(e) = unsafe { self.queues[crate::queues::GRAPHICS].Signal(&self.tiles_fence, value) } {
            fail(format_args!("the tile mappings' fence could not be signalled on the graphics queue ({e})"));
        }
        self.tiles_sent.store(value, Ordering::Relaxed);
    }

    /// The copy queue runs nothing sent to it from here on before the
    /// graphics queue has applied the signalled tile changes to the pieces'
    /// buffers: a wait on the copy queue for the mappings' fence,
    /// unless it waits for that much already or the fence has reached it.
    /// Under the submission lock, as the sends are. No queue waits for
    /// what is sent after its own wait: the fence's signal is on the
    /// graphics queue before this wait is on the copy queue, and a host
    /// queue's wait for the copy queue ([`Host::behind_copies`]) is for a
    /// signal the copy queue got before or gets behind this.
    fn copies_behind_tiles(&self) {
        let value = self.tiles_sent.load(Ordering::Relaxed);
        if value <= self.tiles_waited.load(Ordering::Relaxed) {
            return;
        }
        self.tiles_waited.store(value, Ordering::Relaxed);
        // SAFETY: a plain query.
        if unsafe { self.tiles_fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and a fence of ours, at a value whose signal is
        // on the graphics queue.
        if let Err(e) = unsafe { self.copy_queue.Wait(&self.tiles_fence, value) } {
            fail(format_args!("the copy queue could not be told to wait for the tile mappings ({e})"));
        }
        crate::pieces::copies_waited();
    }

    /// The title's waits put a submission to host queue `queue` behind the
    /// flights `after` names (per host queue, [`Host::execute_late`]): the
    /// other queue's fence value its work is behind by the title's waits,
    /// this one's or an earlier one's on the same queue. What is above it
    /// on the other queue the title left unordered against this submission.
    fn title_ordered(&self, queue: usize, after: [u64; 2]) -> u64 {
        let other = after[crate::queues::other(queue)];
        self.ordered[queue].fetch_max(other, Ordering::AcqRel).max(other)
    }

    /// Before a graphics queue submission's lists (what they touch `g`) go
    /// to the card: behind each compute flight in the air they share
    /// something with ([`meet`]), behind every compute flight if the
    /// layer takes a texture a flight may read through a view picked from
    /// a heap to a copy layout ([`untold`]), and behind a compute flight
    /// whose copy back takes a texture to a copy layout that the lists may
    /// reach so ([`bracketed`]). `floor` is the compute queue's fence value
    /// the title's waits put them behind ([`Host::title_ordered`]).
    fn graphics_lists(&self, g: &Touch, floor: u64) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let Some((shared, untold)) =
            self.flights(COMPUTE, floor, |flights, waited| across(GRAPHICS, g, flights, waited, floor))
        else {
            return;
        };
        self.order(GRAPHICS, shared, crate::queues::WHY_SHARED);
        if let Some((latest, found)) = untold {
            let waited = self.order(GRAPHICS, latest, crate::queues::WHY_UNTOLD);
            crate::queues::untold_textures(GRAPHICS, found, waited);
        }
    }

    /// Before a compute queue submission's lists (what they touch `c`) go
    /// to the card: behind what they need of the graphics queue, and no
    /// more. One wait, for the furthest of
    /// - `title`, the graphics queue's fence value behind the list that
    ///   ends at the bottom-of-pipe write that met the title's value waits
    ///   before them (the flight's own if the write did not end its list);
    /// - with `setup` (a title list with a wait for earlier work), all sent
    ///   to the graphics queue so far;
    /// - the layer's last sends ([`Host::sends_signal`]): its own, or an
    ///   earlier submission's;
    /// - each graphics flight in the air they share something with
    ///   ([`meet`]), every one if the layer takes a texture a flight may
    ///   read through a view picked from a heap to a copy layout
    ///   ([`untold`]), and one whose copy back takes a texture to a copy
    ///   layout that the lists may reach so ([`bracketed`]);
    ///
    /// counted for the reason that asked the furthest (the title's first on
    /// a tie, then a setup list's, the sends', what both touch). `floor` is
    /// the graphics queue's fence value the title's waits put them behind
    /// ([`Host::title_ordered`]).
    fn compute_lists(&self, c: &Touch, title: u64, floor: u64, setup: bool) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut need = (title, crate::queues::WHY_TITLE);
        let mut raise = |value: u64, why: usize| {
            if value > need.0 {
                need = (value, why);
            }
        };
        if setup {
            raise(self.signalled[GRAPHICS].load(Ordering::Acquire), crate::queues::WHY_SETUP);
        }
        raise(self.sends_at.load(Ordering::Acquire), crate::queues::WHY_SEND);
        let mut found = [0; 2];
        if let Some((shared, untold)) = self.flights(GRAPHICS, floor, |flights, waited| across(COMPUTE, c, flights, waited, floor)) {
            raise(shared, crate::queues::WHY_SHARED);
            if let Some((latest, textures)) = untold {
                raise(latest, crate::queues::WHY_UNTOLD);
                found = textures;
            }
        }
        let (value, why) = need;
        let waited = self.order(COMPUTE, value, why) && why == crate::queues::WHY_UNTOLD;
        if found != [0; 2] {
            crate::queues::untold_textures(COMPUTE, found, waited);
        }
    }

    /// Fast path for [`Host::compute_lists`] when [`Host::has_flights`] saw
    /// no graphics flights above `floor`, avoiding building a [`Touch`].
    fn compute_lists_no_flights(&self, title: u64, setup: bool) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut need = (title, crate::queues::WHY_TITLE);
        let mut raise = |value: u64, why: usize| {
            if value > need.0 {
                need = (value, why);
            }
        };
        if setup {
            raise(self.signalled[GRAPHICS].load(Ordering::Acquire), crate::queues::WHY_SETUP);
        }
        raise(self.sends_at.load(Ordering::Acquire), crate::queues::WHY_SEND);
        self.order(COMPUTE, need.0, need.1);
    }

    /// A compute queue submission's lists go behind the relay's last fetch
    /// of card copies' pieces on the graphics queue ([`RELAY_FETCH`]), if
    /// the card has not run it: a wait on the relay's own fence. Called
    /// with [`QUEUE_ORDER`] held up to the lists' `ExecuteCommandLists`, so
    /// that a fetch is either behind them (it waits for every compute flight
    /// sent before it) or ahead of them. (Not in the card's clock's waits:
    /// the compute queue counts as running while it stands there.)
    fn behind_fetch(&self) {
        let mark = {
            let mut mark = RELAY_FETCH.lock().unwrap_or_else(|e| e.into_inner());
            match mark.as_mut() {
                Some(m) if m.told < m.value => {
                    m.told = m.value;
                    Some((m.fence.clone(), m.value))
                }
                _ => None,
            }
        };
        let Some((fence, value)) = mark else { return };
        // SAFETY: a plain query.
        if unsafe { fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and the relay's fence, at a value whose signal
        // is on the graphics queue.
        if let Err(e) = unsafe { self.queues[crate::queues::COMPUTE].Wait(&fence, value) } {
            fail(format_args!("the compute queue could not be told to wait for the relay's fetch ({e})"));
        }
        crate::queues::waited(crate::queues::COMPUTE, crate::queues::WHY_FETCH);
        crate::cardzones::behind(crate::queues::COMPUTE, crate::cardzones::WAIT_FETCH);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` on host queue `queue`
    /// (`crate::queues`), behind the flights whose fence values `after`
    /// names per host queue (the title's value waits before them met by
    /// those flights' bottom-of-pipe writes), and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, queue: usize, after: [u64; 2]) {
        drop(self.execute_late_group(lists, order, queue, after, None));
    }

    /// Split title submissions keep the submission lock across the groups
    /// so other queues cannot insert work between their sends.
    fn execute_late_group<'a>(
        &'a self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        queue: usize,
        after: [u64; 2],
        submitted: Option<std::sync::MutexGuard<'a, [u64; 2]>>,
    ) -> Option<std::sync::MutexGuard<'a, [u64; 2]>> {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return submitted;
        }
        // The profiler's zones of what is done here around the submission.
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Join);
        late_threads();
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            // Every detached list occurs at least once in `order`. Any
            // extra entry reuses the same native recording.
            self.submit(&runs, true, false, queue, after, order.len() == lists.len(), submitted)
        };
        let Some((submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return None;
        };
        let most = {
            let mut line = line();
            let Line { line: items, written, by_copy, lists: flying, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.backs.iter().copied())
                    .chain(closed_in_line(&sent.closed).map(|(_, a, b)| (a, b))),
            );
            join_copy_ranges(
                by_copy,
                sent.back
                    .iter()
                    .flat_map(|(shadow, ranges)| {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.iter().map(move |&(a, b)| (owner, a, b))
                    })
                    .chain(sent.backs.iter().map(|&(a, b)| (0, a, b)))
                    .chain(closed_in_line(&sent.closed)),
            );
            in_air_changed(written, by_copy);
            *flying += order.len();
            items.push(Late::Run(Flight {
                number: sent.number,
                queue: sent.queue,
                fence: sent.fence,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                closed: sent.closed,
                backs: sent.backs,
                touch: sent.touch,
                layers: sent.layers,
                sent_at: sent.sent_at,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes, mark)| Late::Write(at, what, bytes, mark)));
            *flying >= LATE_MOST
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        crate::submitzones::to(crate::submitzones::Place::Most);
        if most {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < LATE_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        // (The lists of landed flights are reset by the lander, which each
        // landing wakes: not here, on the thread the frame waits for, nor
        // on the relay, whose landings every settle waits for.)
        Some(submitted)
    }

    /// Runs `list`, a closed list of frame generation's
    /// (`crate::dlssfg`), on the graphics queue, behind everything sent to
    /// it so far, and signals `fence` with `value` behind it. The list
    /// reads the texture the title presents and textures of the caller's
    /// own, and writes those and the swap chain's buffer: nothing a flight
    /// lands, so it is no flight and nothing settles for it.
    pub(crate) fn run_own(&self, list: &ID3D12GraphicsCommandList, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
        // SAFETY: a closed list, our queue and the caller's fence.
        unsafe {
            crate::residency::execute(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
            self.queues[crate::queues::GRAPHICS].Signal(fence, value)?;
        }
        self.card_sent(crate::queues::GRAPHICS);
        Ok(())
    }

    /// The adapter selected for this device, never the title's emulated adapter.
    pub(crate) fn nr_adapter(&self) -> Option<DXGI_ADAPTER_DESC1> {
        // SAFETY: a live DXGI adapter, queried once when NR is requested.
        unsafe { self.adapter.as_ref()?.GetDesc1() }.ok()
    }

    /// [`Host::run_own`] for a list of the layer's that reads the picture
    /// the title presents and what the title's lists made for it (on
    /// either host queue), and writes only private textures (`crate::dlss::nr`).
    /// Neither is a flight's, so the cross-queue tracking does not see
    /// them: the graphics queue goes behind every compute flight in the
    /// air first, and the list is marked as a send of the layer's, so that
    /// every compute queue submission from here on goes behind it
    /// ([`Host::graphics_send`], [`Host::sends_signal`]). Under the
    /// submission lock, as the layer's other sends are.
    pub(crate) fn run_own_over_picture(
        &self,
        list: &ID3D12GraphicsCommandList,
        fence: &ID3D12Fence,
        value: u64,
    ) -> windows::core::Result<()> {
        let locking = crate::submitzones::within(crate::submitzones::Kind::Lock);
        let _submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        drop(locking);
        self.graphics_send(crate::queues::SEND_LAYER_PASSES, |_| false);
        self.run_own(list, fence, value)
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], true, true, crate::queues::GRAPHICS, [0; 2], false, None) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line { line: items, written, by_copy, lists: flying, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.backs.iter().copied())
                    .chain(closed_in_line(&sent.closed).map(|(_, a, b)| (a, b))),
            );
            join_copy_ranges(
                by_copy,
                sent.back
                    .iter()
                    .flat_map(|(shadow, ranges)| {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.iter().map(move |&(a, b)| (owner, a, b))
                    })
                    .chain(sent.backs.iter().map(|&(a, b)| (0, a, b)))
                    .chain(closed_in_line(&sent.closed)),
            );
            in_air_changed(written, by_copy);
            *flying += 1;
            items.push(Late::Run(Flight {
                number,
                queue: sent.queue,
                fence: sent.fence,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                closed: sent.closed,
                backs: sent.backs,
                touch: sent.touch,
                layers: sent.layers,
                sent_at: sent.sent_at,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes, mark)| Late::Write(at, what, bytes, mark)));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Waits until the thread that lands flights ([`relay_worker`]) has
    /// landed everything in the air ([`late`]) and nothing is being landed.
    /// Every point that settled the flights comes here, so each still sees
    /// title memory, fences and bottom-of-pipe values as after a settle.
    /// `submitted` is the submission lock's value (held by the caller; the
    /// landing thread never takes it); `why` one of the `WHY_` places.
    /// Nothing happens if nothing flies.
    fn settle(&self, _submitted: &mut [u64; 2], why: usize) {
        if !late() {
            return;
        }
        let _zone = larp_tracy::zone!("settle: every flight landed", "why {why}");
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
        relay_wait(why, |line| line.line.is_empty() && !line.settling);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent to host
    /// queue `queue` (the graphics queue without `late`), behind the flights
    /// `after` names, and what is to be done once they have run comes back
    /// with the submission lock still held.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        late: bool,
        own: bool,
        queue: usize,
        after: [u64; 2],
        unique: bool,
        submitted: Option<std::sync::MutexGuard<'a, [u64; 2]>>,
    ) -> Option<(std::sync::MutexGuard<'a, [u64; 2]>, Sent)> {
        sendprep::begin();
        let queue = if late { queue } else { crate::queues::GRAPHICS };
        // Diagnostics, with the fed heap's check: the lists' host queue,
        // for its lines (`crate::heapfeed::Reads::check`).
        #[cfg(feature = "diagnostics")]
        let _fed = crate::heapfeed::Submitting::to(queue);
        // The profiler's zones of the stages from here to the return.
        let _zones = crate::submitzones::submission();
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // Diagnostics: the phases of the submission (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Begin);
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = submitted.unwrap_or_else(|| self.submitted.lock().unwrap_or_else(|e| e.into_inner()));
        let locked = std::time::Instant::now();
        crate::cardmem::placeline::mover();
        crate::submitzones::to(crate::submitzones::Place::Plan);
        let was_working = working(true);
        submitting(1, runs.len());
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        thread_local! {
            static SUBMIT_COPIES: std::cell::RefCell<SubmitCopies> = std::cell::RefCell::new(SubmitCopies::default());
        }
        let mut copies = SUBMIT_COPIES.take();
        prepare_copies(runs, late, &mut copies);
        crate::submitzones::to(crate::submitzones::Place::Blocked);
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if let Some(why) = late_blocked(&copies) {
            sendprep::blocked();
            if why == WHY_READ {
                #[cfg(feature = "diagnostics")]
                let read_settle = ReadSettle::begin(runs);
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| blocked_by(&line.written, &line.by_copy, &copies.items, false).is_none());
                #[cfg(feature = "diagnostics")]
                read_settle.end();
            } else {
                self.settle(&mut submitted, why);
            }
        }
        crate::submitzones::to(crate::submitzones::Place::Sweep);
        tick();
        if crate::poolheap::reset_due() {
            // A frame count alone says nothing about GPU completion. Drain
            // both queues once per reset, under the submission lock, before
            // touching descriptors or starting this submission. No pool,
            // view or slot lock is held while waiting for the relay.
            self.settle(&mut submitted, WHY_SYNC);
            if let Some(keys) = crate::poolheap::reset_views() {
                let slots = crate::descriptor::unmake_reset_views(&keys);
                tracing::debug!(slots, "alias pool: cleared stale object views after a frame reset");
            }
        }
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if sweepfree::enabled() {
            sweepfree::sweep();
        } else if !behind {
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if now_ms() > SWEPT.load(Ordering::Relaxed) + SWEEP_SETTLE_MS {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            #[cfg(feature = "diagnostics")]
            let waiting = std::time::Instant::now();
            self.settle(&mut submitted, WHY_SYNC);
            #[cfg(feature = "diagnostics")]
            {
                READ_SETTLES[6].fetch_add(1, Ordering::Relaxed);
                READ_SETTLES[7].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        crate::submitzones::to(crate::submitzones::Place::Begin);
        let behind = late && flying();
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        // The title's freed view slots whose lists have finished go back to its pool.
        crate::slotfree::send();
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The graphics queue's work of this submission (its sends, and its
        // lists if they run there) goes behind a compute flight the title's
        // value waits before it wait for. Otherwise it waits for compute
        // flights only where a send or the lists touch what they touch
        // ([`Host::graphics_send`], [`Host::graphics_lists`]). Compute
        // lists go behind the graphics queue's work they need, and no more
        // ([`Host::compute_lists`]).
        if queue == crate::queues::GRAPHICS {
            self.order(crate::queues::GRAPHICS, after[crate::queues::COMPUTE], crate::queues::WHY_TITLE);
        }
        let floor = self.title_ordered(queue, after);
        crate::queues::submitted(queue);
        // A title list with a wait for earlier work (its setup lists): the
        // submission goes behind everything submitted before it on both
        // host queues (on the compute queue at [`Host::compute_lists`]); on
        // its own queue the wait is the list's, recorded anew where the
        // list was submitted before with no reset ([`Host::sync_list`]).
        let setup = runs.iter().any(|r| r.repeat().syncs);
        for r in runs {
            let repeat = r.repeat();
            if repeat.again {
                crate::queues::repeated(queue, repeat.syncs, repeat.worked);
            }
        }
        if setup && queue == crate::queues::GRAPHICS {
            self.order(crate::queues::GRAPHICS, submitted[crate::queues::COMPUTE], crate::queues::WHY_SETUP);
        }
        // Coalesce pre-submission `GRAPHICS` helper lists into the submission's
        // `ExecuteCommandLists` batch when submitting title work asynchronously
        // on `GRAPHICS` (never mix helper sends into `execute_own` present copies).
        let mut prelude_sends = (late && !own && queue == crate::queues::GRAPHICS && coalesce_sends()).then(PreludeSends::default);
        // Uploads into title texture objects at the title's events
        // (`crate::texevents`, the video planes): on the queue ahead of
        // every list of this submission.
        self.object_send(this_submission, prelude_sends.as_mut());
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        note_hitch_us(HITCH_PRE_PREP, (started - locked).as_micros() as u64);
        #[cfg(feature = "diagnostics")]
        let (lock, before) = ((locked - called).as_micros() as u64, (started - locked).as_micros() as u64);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        thread_local! {
            static SUBMIT_BATCH: std::cell::RefCell<Batch> = std::cell::RefCell::new(Batch::default());
            static SUBMIT_LISTS: std::cell::RefCell<Vec<Option<ID3D12CommandList>>> = const { std::cell::RefCell::new(Vec::new()) };
            static SUBMIT_PRELUDE: std::cell::RefCell<Vec<PreludeWork<CardFill>>> = const { std::cell::RefCell::new(Vec::new()) };
            static SUBMIT_ENDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
            static SUBMIT_RANGES: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let mut lists = SUBMIT_LISTS.take();
        lists.clear();
        if lists.capacity() < 2 * runs.len() {
            lists.reserve(2 * runs.len() - lists.capacity());
        }
        // Where each run's lists start in `lists`.
        #[cfg(feature = "diagnostics")]
        let mut firsts = (!late && timing()).then(|| Vec::with_capacity(runs.len()));
        let mut batch = SUBMIT_BATCH.take();
        let mut prelude = SUBMIT_PRELUDE.take();
        prelude.clear();
        let mut title_tail: Option<&HostList> = None;
        let fold_barriers = !own && !dred_on();
        #[cfg(feature = "diagnostics")]
        let fold_barriers =
            fold_barriers && firsts.is_none() && crate::capture::folder().is_none() && !crate::passrec::on();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (one run showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        let mut copy_batch = CopyBatch::new();
        if !own {
            // Overlap the first drain with title preparation. Own submissions
            // have no title work to overlap and use only the final drain.
            if crate::heapfeed::queued() {
                crate::submitzones::to(crate::submitzones::Place::SmallSend);
                self.heap_send(this_submission, prelude_sends.as_mut(), &mut copy_batch);
            }
            self.pieces_send(&mut copy_batch);
            if crate::shadow::owned_sends_waiting() {
                self.small_send(this_submission, prelude_sends.as_mut(), &mut copy_batch);
            }
            copy_batch.flush(self, this_submission);
            self.signal_copies();
        }
        crate::submitzones::to(crate::submitzones::Place::AskOnce);
        crate::vmcalls::set(crate::vmcalls::Phase::AskOnce);
        // One write-watch asking for everything the submission refreshes
        // (`crate::watch::ask_once`): per copy, the span of its refreshed
        // ranges.
        {
            let mut add = |shadow: &std::sync::Arc<crate::shadow::Shadow>, a, b| {
                let span = copies.span(shadow);
                span.ask = (span.ask.0.min(a), span.ask.1.max(b));
            };
            // The sources of steps done on the card ([`copy_late`],
            // [`refresh_late`]): whether the title wrote them under the
            // flights' writes is told by this asking.
            PLANNED.with(|p| {
                for planned in p.borrow().values() {
                    match planned {
                        Planned::Copy(source, _, src, len, _) => add(source, *src, *src + *len),
                        Planned::Refresh(pieces) => {
                            for (shadow, a, b) in pieces {
                                add(shadow, *a, *b);
                            }
                        }
                        Planned::Fill(shadow, _, _, _, _, from, to) => add(shadow, *from, *to),
                        Planned::Wait(..) => {}
                    }
                }
            });
            let mut ranges = SUBMIT_RANGES.take();
            ranges.clear();
            ranges.extend(copies.spans.iter().filter_map(|span| {
                (span.ask.0 <= span.ask.1 && !span.shadow.unwatched()).then_some(span.ask)
            }));
            crate::watch::ask_once(&ranges);
            // Steps planned for the card whose source the title wrote under
            // the flights' writes: off the plan, and if that blocks the
            // submission now, the wait it would have had before its steps
            // (only for the flights that write what it reads), and the
            // asking again (the landing wrote title memory).
            let recheck = late && recheck_plan();
            if recheck {
                copies.snapshot(&line());
            }
            if recheck && late_blocked(&copies) == Some(WHY_READ) {
                if let Some(prelude) = &mut prelude_sends {
                    self.flush_prelude_sends(prelude);
                }
                sendprep::blocked();
                let settling = std::time::Instant::now();
                {
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                    relay_wait(WHY_READ, |line| blocked_by(&line.written, &line.by_copy, &copies.items, false).is_none());
                }
                let waited = settling.elapsed();
                CARD_ORDER[7].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                settled += waited;
                crate::watch::ask_once(&ranges);
            }
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if behind && stale_under_flights(&copies.spans) {
                if let Some(prelude) = &mut prelude_sends {
                    self.flush_prelude_sends(prelude);
                }
                sendprep::blocked();
                let settling = std::time::Instant::now();
                self.settle(&mut submitted, WHY_STALE);
                settled += settling.elapsed();
                crate::watch::ask_once(&ranges);
            }
            SUBMIT_RANGES.set(ranges);
        }
        crate::vmcalls::set(crate::vmcalls::Phase::Refresh);
        let mut noted = PreludeNotes::default();
        // Where groups of `lists` end ([`Host::send_groups`]).
        let mut ends = SUBMIT_ENDS.take();
        ends.clear();
        let fill_waits = PLANNED.with(|p| {
            let planned = p.borrow();
            if !planned.values().any(|plan| matches!(plan, Planned::Wait(..))) {
                return None;
            }
            let mut waits = FastMap::<usize, Vec<_>>::default();
            for plan in planned.values() {
                if let &Planned::Wait(list, a, b) = plan {
                    waits.entry(list).or_default().push((a, b));
                }
            }
            Some(waits)
        });
        for (i, list) in runs.iter().enumerate() {
            crate::submitzones::to(crate::submitzones::Place::Steps);
            // Fills of this list to be done on the CPU once the flights
            // that write their bytes have landed ([`fill_late`]): waited
            // for here, with no list's steps under way.
            if let Some(waits) = fill_waits.as_ref().and_then(|w| w.get(&i)) {
                let met = |line: &Line| waits.iter().any(|&(a, b)| touches(&line.written, a, b));
                if met(&line()) {
                    if let Some(prelude) = &mut prelude_sends {
                        self.flush_prelude_sends(prelude);
                    }
                    sendprep::blocked();
                    let waiting = std::time::Instant::now();
                    {
                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                        relay_wait(WHY_READ, |line| !met(line));
                    }
                    let waited = waiting.elapsed();
                    FILL_LATE[1].fetch_add(1, Ordering::Relaxed);
                    FILL_LATE[2].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                    settled += waited;
                }
            }
            list.run_deferred(&mut batch);
            sendprep::prepared();
            crate::submitzones::to(crate::submitzones::Place::Preludes);
            #[cfg(feature = "diagnostics")]
            if let Some(firsts) = &mut firsts {
                firsts.push(lists.len());
            }
            let repeat = list.repeat();
            let repeat_sync = repeat.again && repeat.syncs;
            queue_prelude(&mut prelude, repeat_sync, list.prelude_fills(&mut noted));
            let released = list.released();
            let write_mark = late && list.ends_at_write();
            let folded = list.fold_barriers(fold_barriers && !released, unique, || {
                can_fold_here(title_tail.is_some(), !prelude.is_empty(), write_mark, || {
                    let next = runs.get(i + 1)?;
                    if next.released() {
                        return None;
                    }
                    Some((next.gpu_work.load(Ordering::Relaxed), next.repeat(), next.has_dirty(DIRTY_CARD_FILLS)))
                })
            });
            let send_title_list = !released && folded.is_none() && (own || list.has_gpu_work());
            if let Some(batches) = folded {
                list.layouts_submitted();
                queue_barriers(&mut prelude, batches);
            }
            #[cfg(feature = "diagnostics")]
            let separate = firsts.is_some();
            #[cfg(not(feature = "diagnostics"))]
            let separate = false;
            let standalone = if send_title_list || write_mark || separate {
                let tail = title_tail.take();
                let standalone = self.flush_prelude(queue, this_submission, &mut prelude, tail, &mut lists);
                if let Some(title) = tail {
                    title.finish_pending_close();
                }
                standalone
            } else {
                false
            };
            if i == 0 || standalone {
                crate::cardzones::layers_before(i, queue);
            }
            // A released, empty, or folded native list is skipped here.
            // Its deferred work and the value-write group still count.
            if !send_title_list {
                crate::allocators::skipped();
            } else {
                #[cfg(feature = "diagnostics")]
                if list.untouched() {
                    crate::allocators::sent_untouched();
                }
                // Its title barriers run, in this order: the layouts they
                // leave are the textures' from here.
                list.layouts_submitted();
                lists.push(Some((*list.list).clone()));
            }
            if send_title_list && can_append_prelude(unique && fold_barriers, write_mark, separate) && list.pending_close() {
                title_tail = Some(*list);
            } else {
                list.finish_pending_close();
            }
            // A list that ends at a bottom-of-pipe value write a queue may
            // wait for ends a group: the fence is signalled behind it, and
            // the write counts from there, not from the end of the flight.
            if write_mark {
                ends.push(lists.len());
            }
        }
        let mut tail = if share_trailing_prelude(title_tail.is_some(), !prelude.is_empty(), late && fold_barriers) {
            // This maintenance follows the last fence mark. Copy-backs and
            // compares can use its open recording in the same fence group.
            Some(self.open_prelude(queue, &mut prelude))
        } else {
            self.flush_prelude(queue, this_submission, &mut prelude, title_tail, &mut lists);
            title_tail.map(SubmissionTail::Title)
        };
        crate::cardzones::layers_before(runs.len(), queue);
        // Copies of the textures the title reads by raw address
        // (`crate::copyback`), behind the lists that wrote them; every
        // host texture's layouts are as the lists leave them.
        if !own {
            crate::copyback::behind(self, runs, this_submission, &mut noted.moves, &mut tail);
        }
        crate::submitzones::to(crate::submitzones::Place::Flush);
        batch.flush();
        let card_copies = std::mem::take(&mut batch.card_copies);
        SUBMIT_BATCH.set(batch);
        crate::submitzones::to(crate::submitzones::Place::Snapshots);
        crate::watch::ask_once_end();
        crate::vmcalls::set(crate::vmcalls::Phase::Snapshot);
        // The snapshots of the ranges shaders may write, left for now
        // (`crate::shadow::take_snapshots`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        crate::vmcalls::set(crate::vmcalls::Phase::CardBefore);
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late;
        if flown && self.card_results_low() {
            if let Some(prelude) = &mut prelude_sends {
                self.flush_prelude_sends(prelude);
            }
            sendprep::blocked();
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        // Textures of the title's events (`crate::texevents`): their copies
        // ahead of this submission's lists, then the slots the events wrote.
        // Flush alias-pool tile mappings first in case any texture target is
        // a newly created tiled alias-pool member.
        crate::poolheap::send(self);
        crate::submitzones::to(crate::submitzones::Place::TextureSend);
        self.texture_send(this_submission, prelude_sends.as_mut());
        // Buffer objects (`crate::bufobj`, diagnostics): the lists that used
        // one while a write lock on it was open, against the lock now; and
        // the check's sweep, once a frame.
        // An object a list used under an open write lock: the title wrote
        // the bytes the list reads before it recorded the use, and the
        // close that would send them up has not come or comes later. Its
        // bytes as they are now go up ahead of this submission, as the
        // console's GPU reads them when the list runs.
        // Each object goes up once a submission however many of its lists used it: every
        // upload lands ahead of all of them and reads the same title memory.
        thread_local! {
            static SENT_OBJECTS: std::cell::RefCell<FastSet<usize>> =
                std::cell::RefCell::new(FastSet::default());
        }
        SENT_OBJECTS.with(|cell| {
            let mut sent_objects = cell.borrow_mut();
            sent_objects.reuse();
            for l in runs.iter() {
                // Diagnostics: the list's uses of textures against the title's
                // barriers, in the order of submission.
                #[cfg(feature = "diagnostics")]
                crate::barriers::submitted(l);
                let used = l.take_open_uses();
                for object in used.iter().filter(|o| o.in_class()) {
                    if !sent_objects.insert(std::sync::Arc::as_ptr(object) as usize) {
                        continue;
                    }
                    crate::bufobj::lock_event(object);
                    if matches!(crate::shadow::object_written(object), crate::bufobj::Closed::Sent) {
                        crate::bufobj::sent_at_submission(object.len as u64);
                    }
                }
                #[cfg(feature = "diagnostics")]
                if !used.is_empty() {
                    crate::bufobj::submitting(used);
                }
            }
        });
        #[cfg(feature = "diagnostics")]
        crate::bufobj::check::sweep();
        #[cfg(feature = "diagnostics")]
        crate::shadow::object_check_sweep();
        // Take the pieces and their mappings alongside the other late uploads.
        crate::submitzones::to(crate::submitzones::Place::PiecesSend);
        self.pieces_send(&mut copy_batch);
        // Taken buffers' and buffer objects' bytes
        // (`crate::shadow::owned_sends`): up ahead of everything.
        crate::submitzones::to(crate::submitzones::Place::SmallSend);
        if crate::shadow::owned_sends_waiting() {
            self.small_send(this_submission, prelude_sends.as_mut(), &mut copy_batch);
        }
        // Drain the fed-heap writes announced during preparation. The
        // submission's lists run behind both the scatter and copy queues.
        if crate::heapfeed::queued() {
            self.heap_send(this_submission, prelude_sends.as_mut(), &mut copy_batch);
        }
        copy_batch.flush(self, this_submission);
        // `LARP_HEAP_DIRECT` / `LARP_OBJECT_DIRECT`: past the last take of
        // queued heap copies and object uploads, cut this submission so writes
        // in place decided before it land before the GPU sees it.
        crate::heapfeed::cut(this_submission);
        // P0: `EXECUTED` must reach this cut on every path past it; fired
        // after the execute below, with the drop as backstop.
        let mut cut_executed = CutExecuted::executed(this_submission);
        // Signal after the copy uploads so the fence can complete during
        // tile mapping and the rest of submission preparation.
        self.signal_copies();
        // Tile mappings of reserved buffers (`crate::sparse`): the memory of
        // what the lists of this submission and later ones use, on the
        // graphics queue ahead of them.
        crate::sparse::send(self);
        // Tile mappings of the alias pool's reserved copies (`crate::poolheap`),
        // likewise ahead of the lists (larpcity/larp#5693).
        crate::poolheap::send(self);
        crate::submitzones::to(crate::submitzones::Place::CardBefore);
        let back = declared_writes(runs, &copies.writes);
        copies.reset();
        SUBMIT_COPIES.set(copies);
        let card = self.card_before(&back, card_copies, flown, tail.as_ref(), prelude_sends.as_mut());
        if let Some(tail) = tail {
            tail.close(this_submission, &mut lists);
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        // The first graphics group signals after the prepended helper lists.
        let defer_sends_signal = if prelude_sends.as_ref().is_some_and(|prelude| !prelude.is_empty()) {
            self.sends_made.swap(false, Ordering::Relaxed)
        } else {
            self.sends_signal(&mut submitted, late);
            false
        };
        let prepared = std::time::Instant::now();
        // What the lists touch, kept with the flight for the other queue's
        // work while they may run; the lists behind the other queue's
        // flights they need. (Every signal of a host queue is made under the
        // submission lock: the next on `queue` is this submission's first.)
        let touch = if late {
            let from = submitted[queue];
            if own {
                let t = Box::new(Touch::of(runs, card.as_ref(), &noted, from));
                if queue == crate::queues::GRAPHICS {
                    self.graphics_lists(&t, floor);
                } else {
                    self.compute_lists(&t, after[crate::queues::GRAPHICS], floor, setup);
                }
                Some(FlightTouch::Ready(t))
            } else if queue == crate::queues::GRAPHICS {
                if self.has_flights(crate::queues::COMPUTE, floor) {
                    let t = Box::new(Touch::of(runs, card.as_ref(), &noted, from));
                    self.graphics_lists(&t, floor);
                    Some(FlightTouch::Ready(t))
                } else {
                    Some(FlightTouch::Pending {
                        noted,
                        from,
                        built: std::sync::OnceLock::new(),
                    })
                }
            } else if self.has_flights(crate::queues::GRAPHICS, floor) {
                let t = Box::new(Touch::of(runs, card.as_ref(), &noted, from));
                self.compute_lists(&t, after[crate::queues::GRAPHICS], floor, setup);
                Some(FlightTouch::Ready(t))
            } else {
                self.compute_lists_no_flights(after[crate::queues::GRAPHICS], setup);
                Some(FlightTouch::Pending {
                    noted,
                    from,
                    built: std::sync::OnceLock::new(),
                })
            }
        } else {
            None
        };
        if late {
            crate::submitzones::to(crate::submitzones::Place::Execute);
            let signalled = crate::submitzones::host(|| {
                // The compute queue's lists and the relay's fetch go to the
                // queues one at a time ([`Host::behind_fetch`]).
                let _order = (queue == crate::queues::COMPUTE).then(|| {
                    let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                    self.behind_fetch();
                    order
                });
                // Prepend coalesced `GRAPHICS` helper lists into this batch and
                // shift group end indices accordingly.
                if let Some(ref mut prelude) = prelude_sends {
                    prelude.prepend_into(&mut lists, &mut ends);
                }
                // A group that would end with the submission's last list
                // is the submission itself.
                ends.retain(|&end| end < lists.len());
                // Behind every copy the copy queue was sent so far, whichever
                // thread queued it: the lists may read what any of them copies,
                // AND `pieces_send`/`small_send`/`heap_send` (which run even on
                // `execute_own` submissions) tie copy-queue command allocators
                // (`keep_copy`), retired upload/dst buffers (`retire`), and
                // staging arenas to `this_submission`'s completion on `queue`.
                // Skipping this wait on `own` lets a 0.05 ms Present finish and
                // reset/free copy-queue allocators & buffers mid-DMA (0x887A0006).
                self.behind_copies(queue);
                self.send_groups(&mut submitted, queue, &lists, &ends)
            });
            cut_executed.fire();
            self.card_sent(queue);
            lists.clear();
            SUBMIT_LISTS.set(lists);
            prelude.clear();
            SUBMIT_PRELUDE.set(prelude);
            ends.clear();
            SUBMIT_ENDS.set(ends);
            crate::submitzones::to(crate::submitzones::Place::After);
            let (marks, fence) = match signalled {
                Ok(sent) => sent,
                Err(e) => fail(format_args!("a submission sent ahead could not be followed by a signal ({e})")),
            };
            if let Some(ref mut prelude) = prelude_sends {
                prelude.finish(self);
            }
            if defer_sends_signal {
                let mark = marks.first().copied().unwrap_or(fence);
                self.sends_at.store(mark, Ordering::Release);
            }
            let mut closed: Vec<Closed> = Vec::new();
            let mut backs = Vec::new();
            let mut writes = Vec::new();
            let mut group = 0;
            for list in runs {
                if list.has_dirty(DIRTY_CARD_CLOSED) {
                    for (copy, address, len, from) in list.card_closed.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                        let range = (*address, *address + *len);
                        match closed
                            .iter_mut()
                            .find(|(c, _, f)| std::sync::Arc::ptr_eq(c, copy) && std::sync::Arc::ptr_eq(f, from))
                        {
                            Some((_, ranges, _)) => {
                                if !ranges.contains(&range) {
                                    ranges.push(range);
                                }
                            }
                            None => closed.push((copy.clone(), vec![range], from.clone())),
                        }
                    }
                }
                let deferred = list.deferred();
                backs.extend(deferred.backs.iter().filter_map(|&(_, at, [row, rows, pitch])| {
                    if row == 0 || rows == 0 {
                        return None;
                    }
                    let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
                    Some((at, at.saturating_add(span)))
                }));
                // Each write counts from the signal behind its list's group.
                let mark = marks.get(group).copied().unwrap_or(fence);
                writes.extend(deferred.writes.iter().map(|&(at, what, bytes)| (at, what, bytes, mark)));
                group += usize::from(deferred.ends_at_write);
            }
            let prep_us = (prepared - started).saturating_sub(settled).as_micros() as u64;
            SUBMISSION_US[0].fetch_add(prep_us, Ordering::Relaxed);
            note_hitch_us(HITCH_PREP, prep_us);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock, before);
            let sent = Sent {
                number: this_submission,
                queue,
                fence,
                card,
                back,
                closed,
                backs,
                writes,
                touch,
                layers: crate::cardzones::layers_sent(runs.len(), queue),
                sent_at: crate::cardzones::sent_at(),
            };
            sendprep::sent(&sent, runs.len());
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`LARP_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if let Some(firsts) = &firsts {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        crate::submitzones::to(crate::submitzones::Place::Sync);
        submitting(2, runs.len());
        crate::vmcalls::set(crate::vmcalls::Phase::Card);
        // Behind every copy the copy queue was sent so far, as above.
        self.behind_copies(crate::queues::GRAPHICS);
        for (i, group) in groups.iter().enumerate() {
            let _zone = larp_tracy::zone!("synchronous submission: run and wait");
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                let waited = self.send_lists(&mut submitted, crate::queues::GRAPHICS, group).and_then(|value| {
                    self.card_sent(crate::queues::GRAPHICS);
                    self.fences[crate::queues::GRAPHICS].SetEventOnCompletion(value, self.event)
                });
                match waited {
                    Ok(()) => {
                        working(false);
                        let _waiting = crate::submitzones::within(crate::submitzones::Kind::Landings);
                        let _noted = crate::stall::doing(crate::stall::Doing::CardWait, this_submission);
                        let on_slow = || {
                            #[cfg(feature = "diagnostics")]
                            {
                                let held = if timing() { &runs[i..=i] } else { &runs[..] };
                                tracing::warn!(lists = held.len(), submission = this_submission, "host submission: not finished after 5 s; its lists follow");
                                for (n, run) in held.iter().enumerate() {
                                    let pipelines = run.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone();
                                    let notes = run.notes.lock().unwrap_or_else(|e| e.into_inner());
                                    tracing::warn!("  unfinished list {n}: {} commands, pipelines {pipelines:?}", notes.len());
                                    // (all of them: the one the card stopped in may be the
                                    // list's first, as vkd3d-proton's breadcrumbs showed)
                                    for note in notes.iter().take(400) {
                                        tracing::warn!("  unfinished list {n} command: {}", note.0.chars().take(6000).collect::<String>());
                                    }
                                }
                            }
                        };
                        if cardwait::mode() != cardwait::Mode::Off {
                            cardwait::wait(self.event, "a synchronous submission", on_slow);
                        } else {
                            #[cfg(feature = "diagnostics")]
                            if WaitForSingleObject(self.event, 5000) == windows::Win32::Foundation::WAIT_TIMEOUT {
                                on_slow();
                                wait_long(self.event, "a host submission");
                                tracing::warn!(ms = started.elapsed().as_millis(), submission = this_submission, "host submission: finished after all");
                            }
                            #[cfg(not(feature = "diagnostics"))]
                            WaitForSingleObject(self.event, INFINITE);
                        }
                        stood(started);
                        working(true);
                    }
                    // Not sent, or sent and not waited for: what follows
                    // counts this submission finished, and what it retired
                    // is freed on that count, under lists that may run.
                    Err(e) => fail(format_args!("a synchronous submission could not be sent and waited for ({e})")),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency() }.unwrap_or(1);
                let mut timed = 0.0;
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    timed += ms;
                    crate::copystat::command_took(&op, ms);
                }
                // What the wait took past the timed commands.
                use crate::copystat::C;
                let outside = (started.elapsed().as_secs_f64() * 1e3 - timed).max(0.0);
                crate::copystat::add(C::TimedGroups, 1);
                crate::copystat::add(if i == 0 { C::TimedOutsideFirstUs } else { C::TimedOutsideUs }, (outside * 1e3) as u64);
                let notes = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                crate::copystat::add(C::UntimedCommands, notes.saturating_sub(STAMPS as usize - 1) as u64);
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::debug!(ms = started.elapsed().as_millis(), commands, "host lists: a slow one (timing run)");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::debug!("  slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        cut_executed.fire();
        crate::cardzones::layers_unread();
        FINISHED.store(this_submission, Ordering::Release);
        let gpu = prepared.elapsed();
        let prep_us = (prepared - started).as_micros() as u64;
        let gpu_us = gpu.as_micros() as u64;
        SUBMISSION_US[0].fetch_add(prep_us, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu_us, Ordering::Relaxed);
        note_hitch_us(HITCH_PREP, prep_us);
        note_hitch_us(HITCH_GPU_WAIT, gpu_us);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|s| s.to_string()).collect::<Vec<_>>())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|s| s.to_string()).collect::<Vec<_>>())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "host submission: slow, over 250 ms");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            // Flights sent ahead were settled before this submission was
            // sent: the card stood in one of these lists.
            for (n, run) in runs.iter().enumerate() {
                let pipelines = run.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone();
                tracing::error!("the submission at the removal, list {n} of {}: pipelines {pipelines:?}", runs.len());
            }
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        crate::vmcalls::set(crate::vmcalls::Phase::Back);
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        lists.clear();
        SUBMIT_LISTS.set(lists);
        prelude.clear();
        SUBMIT_PRELUDE.set(prelude);
        ends.clear();
        SUBMIT_ENDS.set(ends);
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock, before);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if crate::host::late() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        // What waited for this submission goes once the submission lock is
        // let go (the drops need no lock of ours, and no other submission
        // need wait for them), and still before the caller hears that the
        // submission is done.
        drop(submitted);
        bury(this_submission);
        working(was_working);
        None
    }

    /// With `LARP_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (the whole
    /// command in a diagnostics build, the program in one without; or, in
    /// lists that never started, the pipelines they bind). Without it, a
    /// line saying it was off and how to turn it on: the runtime's
    /// "unsupported" (0x887A0004) for the breadcrumbs then means only that
    /// none were recorded.
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            // vkd3d-proton has only the settings, as stubs: no data.
            return if dred_hw_on() { "; no device-removed data from this D3D12".to_owned() } else { DRED_OFF.to_owned() };
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            match dred.GetPageFaultAllocationOutput1() {
                Ok(fault) if fault.PageFaultVA != 0 => {
                    let va = fault.PageFaultVA;
                    fault_va = Some(va);
                    text.push_str(&format!("; page fault at GPU address {va:#x}"));
                    for (what, head) in [
                        ("allocations it lies in", fault.pHeadExistingAllocationNode),
                        ("recently freed allocations it lay in", fault.pHeadRecentFreedAllocationNode),
                    ] {
                        let mut names = Vec::new();
                        let mut node = head;
                        while let Some(n) = node.as_ref()
                            && names.len() < 8
                        {
                            let name = if n.ObjectNameW.is_null() {
                                "unnamed".to_owned()
                            } else {
                                n.ObjectNameW.to_string().unwrap_or_default()
                            };
                            names.push(format!("{name} ({})", allocation_kind(n.AllocationType)));
                            node = n.pNext;
                        }
                        if names.is_empty() {
                            text.push_str(&format!("; {what}: none"));
                        } else {
                            text.push_str(&format!("; {what}: {}", names.join(", ")));
                        }
                    }
                    text.push_str(&crate::shadow::near(va));
                    text.push_str(&crate::descriptor::host::near_heaps(va));
                }
                Ok(_) if dred_hw_on() => text.push_str("; no page fault recorded"),
                Err(e) if dred_hw_on() => text.push_str(&format!("; no page-fault data ({e})")),
                _ => {}
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(_) if !dred_hw_on() => {
                    text.push_str(DRED_OFF);
                    return text;
                }
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (commands done of those recorded), in
            // the runtime's order, by its place in `runs`.
            let mut progress = Vec::new();
            let mut stopped = 0;
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                let list = index.map_or_else(|| "another list".to_owned(), |i| format!("list {i}"));
                progress.push(format!("{list} {done}/{}", p.BreadcrumbCount));
                stopped += usize::from(done < p.BreadcrumbCount);
                node = p.pNext;
            }
            if progress.is_empty() {
                text.push_str(
                    "; DRED returned no command lists. The failing operation is unknown.",
                );
            } else {
                text.push_str(&format!("; breadcrumbs (commands done/recorded): {}", progress.join(", ")));
                if stopped == 0 {
                    text.push_str(
                        "; every reported command list had finished. The failing operation is unknown.",
                    );
                }
            }
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} ({})",
                        p.BreadcrumbCount,
                        op_text(history[done as usize])
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    // The k-th marker command is the k-th note.
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12 debug layer: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// Runs `f` with this thread's lazily created [`TargetViews`], clearing the
    /// descriptor caches if [`TARGET_VIEW_EPOCH`] has advanced since last use.
    #[inline]
    fn with_target_views<R>(&self, f: impl FnOnce(&mut TargetViews) -> R) -> R {
        TARGET_VIEWS.with(|cell| {
            let mut slot = cell.borrow_mut();
            let views = slot.get_or_insert_with(|| {
                let heap = |kind, count| {
                    // SAFETY: a plain creation on our device.
                    unsafe {
                        self.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: kind,
                            NumDescriptors: count,
                            ..Default::default()
                        })
                    }
                    .unwrap_or_else(|e| fail(format_args!("no heap for a thread's target views ({e})")))
                };
                let rtvs = heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, RTV_CACHE_SLOTS as u32 + TARGET_SLOTS);
                let dsvs = heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, DSV_CACHE_SLOTS as u32 + 1);
                // SAFETY: plain queries of live heaps; start handles never change.
                let (rtv_start, dsv_start) = unsafe {
                    (
                        rtvs.GetCPUDescriptorHandleForHeapStart().ptr,
                        dsvs.GetCPUDescriptorHandleForHeapStart().ptr,
                    )
                };
                TargetViews {
                    _rtvs: rtvs,
                    _dsvs: dsvs,
                    rtv_start,
                    dsv_start,
                    epoch: TARGET_VIEW_EPOCH.load(Ordering::Acquire),
                    rtv_cache: ViewSlotCache::new(),
                    dsv_cache: ViewSlotCache::new(),
                }
            });
            let current = TARGET_VIEW_EPOCH.load(Ordering::Acquire);
            if views.epoch != current {
                views.rtv_cache.clear();
                views.dsv_cache.clear();
                views.epoch = current;
            }
            f(views)
        })
    }

    /// A host render target view of `resource` in this thread's cached render
    /// target heap ([`TargetViews`]), valid across draws until invalidated or
    /// evicted (and pinned for at least [`RTV_PIN_WINDOW`] calls so simultaneous
    /// targets of a draw never collide).
    pub(crate) fn rtv(
        &self,
        slot: u32,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(slot < TARGET_SLOTS, "render target slot {slot}");
        let raw = resource.map_or(0usize, |r| r.as_raw() as usize);
        let desc_key = match desc {
            None => Some(None),
            Some(d) => rtv_desc_key(d).map(Some),
        };
        self.with_target_views(|views| {
            let (index, hit) = match desc_key {
                Some(dk) => views.rtv_cache.lookup_or_alloc((raw, dk)),
                None => (RTV_CACHE_SLOTS + (slot % TARGET_SLOTS) as usize, false),
            };
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: views.rtv_start + index * self.rtv_size as usize,
            };
            if hit {
                return handle;
            }
            // A view of a mip or slice the host texture does not have is a
            // typed null view instead (`descriptor::host::in_texture`: a render
            // target view's description is laid out as an unordered access
            // view's): the host would draw into memory that is not the
            // texture's.
            let resource = match (resource, desc) {
                (Some(texture), Some(d))
                    if !crate::descriptor::host::in_texture(
                        texture,
                        &crate::descriptor::host::view_words(d),
                        2,
                        true,
                    ) =>
                {
                    None
                }
                _ => resource,
            };
            // SAFETY: a slot of this thread's heap and a live resource, or none
            // with a description (a typed null view).
            unsafe {
                self.device
                    .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            }
            handle
        })
    }

    /// A host depth view of `resource` in this thread's cached depth heap
    /// ([`TargetViews`]).
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let raw = resource.as_raw() as usize;
        let desc_key = match desc {
            None => Some(None),
            Some(d) => dsv_desc_key(d).map(Some),
        };
        self.with_target_views(|views| {
            let (index, hit) = match desc_key {
                Some(dk) => views.dsv_cache.lookup_or_alloc((raw, dk)),
                None => (DSV_CACHE_SLOTS, false),
            };
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: views.dsv_start + index * self.dsv_size as usize,
            };
            if hit {
                return handle;
            }
            // SAFETY: a slot of this thread's depth heap and a live resource.
            unsafe {
                self.device
                    .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            }
            handle
        })
    }
}

impl Drop for HostList {
    fn drop(&mut self) {
        self.finish_pending_close();
        return_card_constants(&self.card_constants);
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                crate::hostmem::committed(Pool::Diagnostics, &readback, back.as_ref()?);
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                // The head, and the placements the note ends with (`{mem
                // ...}`, which the sums by placement read): a dispatch's
                // note runs to thousands of characters, and cut at 300
                // those sums saw only the shortest notes.
                let full = &notes[i].0;
                let mut text: String = full.chars().take(300).collect();
                if text.len() < full.len()
                    && let Some(at) = full.rfind(" {mem ")
                {
                    text.push_str(&full[at..]);
                }
                (ticks as f64 * 1e3 / frequency.max(1) as f64, text)
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        self.prepare_close();
        self.close_native();
    }

    /// Finish the title's recording work on its worker. Keep a bounded
    /// number of native lists available to the submitter for maintenance
    /// appended after the title's final command unless `LARP_DEFER_CLOSE=0`
    /// forces eager worker close.
    pub(crate) fn close_title(&self) {
        self.prepare_close();
        let can_park = defer_close() && self.gpu_work.load(Ordering::Relaxed) >= GPU_COMMANDS && late() && !dred_on();
        #[cfg(feature = "diagnostics")]
        let can_park = can_park && crate::capture::folder().is_none() && !crate::passrec::on();
        if can_park
            && PENDING_CLOSES
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < MOST_PENDING_CLOSES).then_some(n + 1))
                .is_ok()
        {
            self.pending_close.store(true, Ordering::Release);
        } else {
            self.close_native();
        }
    }

    fn pending_close(&self) -> bool {
        self.pending_close.load(Ordering::Acquire)
    }

    fn finish_pending_close(&self) {
        if self.pending_close() {
            self.close_native();
            self.pending_close.store(false, Ordering::Relaxed);
            PENDING_CLOSES.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn prepare_close(&self) {
        self.flush_pending_barriers();
        crate::query::close(self);
        self.card_budget_out();
        // The fills held for the close (`crate::fillclose`), on the thread
        // that closes the list.
        self.deferred().at_close.run(true);
        // After everything else the list records.
        self.own_back();
    }

    fn close_native(&self) {
        self.flush_pending_barriers();
        if self.has_gpu_work() {
            crate::cardzones::close(self);
        } else {
            self.zones.reset();
        }
        #[cfg(feature = "diagnostics")]
        if self.has_gpu_work() && let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        self.closed_side(LEASE_LIST);
    }

    /// Opens the list for recording on one of this thread's allocators,
    /// with nothing of its last recording kept. Only after the list's last
    /// submission finished (a host list is submitted again only after
    /// that), and with the list closed.
    pub(crate) fn reset(&self) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.finish_pending_close();
        self.clear();
        self.open();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// [`HostList::reset`] for a list given back ([`HostList::release`]) or
    /// with nothing recorded since: it is opened, and holds nothing of what
    /// it held before.
    pub(crate) fn open(&self) {
        if let Err(e) = self.open_side(LEASE_LIST, &self.list) {
            fail(format_args!("a host command list did not reset ({e})"));
        }
    }

    /// Once the list's last submission finished, with the list closed: what
    /// it kept for its commands goes, as at [`HostList::reset`], and its
    /// recording and its list behind's give their
    /// allocators back. It stays closed and holds nothing to run
    /// ([`HostList::released`]) until it is opened again.
    pub(crate) fn release(&self) {
        self.finish_pending_close();
        self.clear();
        *self.leases.lock().unwrap_or_else(|e| e.into_inner()) = [None, None];
    }

    /// Whether the list was given back ([`HostList::release`]) and not
    /// opened since: it holds nothing, and its allocator may have been
    /// reset, so it is not to be run.
    pub(crate) fn released(&self) -> bool {
        self.leases.lock().unwrap_or_else(|e| e.into_inner())[LEASE_LIST].is_none()
    }

    /// Opens `list` (this list or its list behind: `side`, a
    /// place in [`HostList::leases`]) on one of this thread's allocators;
    /// the side's last recording gives its allocator back first. Only once
    /// the side's last submission has finished.
    fn open_side(&self, side: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
        let mut leases = self.leases.lock().unwrap_or_else(|e| e.into_inner());
        leases[side] = None;
        let kind = if self.compute { crate::allocators::COMPUTE } else { crate::allocators::DIRECT };
        let lease = crate::submitzones::host(|| crate::allocators::open(kind, list))?;
        leases[side] = Some(lease);
        Ok(())
    }

    /// The side `side` was closed ([`HostList::open_side`]).
    fn closed_side(&self, side: usize) {
        if let Some(lease) = &self.leases.lock().unwrap_or_else(|e| e.into_inner())[side] {
            lease.closed();
        }
    }

    #[inline(always)]
    fn mark_dirty(&self, bits: u16) {
        mark_fields(&self.dirty, bits);
    }

    #[inline(always)]
    fn has_dirty(&self, bit: u16) -> bool {
        self.dirty.load(Ordering::Relaxed) & bit != 0
    }

    /// What the list kept for its last recording goes. Only after the
    /// list's last submission finished.
    fn clear(&self) {
        self._alive.used();
        self.id.store(fresh_id(), Ordering::Relaxed);
        self.gpu_work.store(GPU_EMPTY, Ordering::Relaxed);
        let dirty = self.dirty.swap(0, Ordering::Relaxed);
        if dirty & DIRTY_SYNCED_TWIN != 0 {
            self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if dirty & DIRTY_BARRIER_BATCHES != 0 {
            self.barrier_batches.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.has_pending_barriers.swap(false, Ordering::Relaxed) {
            self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.indirect_epoch.store(0, Ordering::Relaxed);
        {
            let mut deferred = self.deferred();
            let had_held = !deferred.copies_held.is_empty();
            deferred.clear();
            if had_held {
                for set in &self.held_lately {
                    for held in &set.0 {
                        held.store(0, Ordering::Relaxed);
                    }
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::texlevels::reset(std::ptr::from_ref(self) as usize);
        crate::query::reset(self);
        self.zones.reset();
        if dirty & DIRTY_NAMED != 0 {
            self.named.lock().unwrap_or_else(|e| e.into_inner()).clear();
            for u in &self.used_lately_copy {
                u.store(0, Ordering::Relaxed);
            }
        }
        if dirty & DIRTY_ENTRIES != 0 {
            self.entries.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if dirty & DIRTY_AWAY != 0 {
            self.away.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if dirty & DIRTY_TWINS != 0 {
            self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.pass_state.store(false, Ordering::Relaxed);
        if dirty & DIRTY_PIPELINES != 0 {
            self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if dirty & DIRTY_CARD_READS != 0 {
            self.card_reads.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.rt_read.store(false, Ordering::Relaxed);
        self.rt_write.store(false, Ordering::Relaxed);
        self.repeat.store(0, Ordering::Relaxed);
        if dirty & DIRTY_CARD_CONSTANTS != 0 {
            // Every submission of the list has run: return slabs to the global
            // spare pool so idle command lists pin zero `Pool::Bind` VRAM.
            return_card_constants(&self.card_constants);
        }
        if dirty & DIRTY_NOTES != 0 {
            self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if dirty & DIRTY_SCRATCH != 0 {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            give_chunks(&mut scratch.chunks);
        }
    }

    /// A command of the title's about to be recorded uses title texture
    /// `resource`, host copy `copy`, in a way that needs legacy state
    /// `wanted` (a target, a depth target read or written, a shader's read
    /// or unordered access, a copy's or resolve's side). The list records
    /// no layout change for it: the title's barriers have the texture in a
    /// layout that holds the use (`crate::barriers`; diagnostics count a
    /// use they do not, `crate::barriers::used`). Noted: that the list
    /// names the texture and whether it writes it ([`Touch`]), and a write
    /// for the copy back (`crate::copyback`). A texture of the layer's own
    /// (an object at a loaded handle) is moved for the use
    /// ([`HostList::own_use`]).
    ///
    /// Whether the use is another than the list's last of the texture: a
    /// write after a read or another write, a read after a write, or the
    /// first ([`Named::last`]).
    /// Records that at least one GPU-observable command was recorded into
    /// this host list since it opened.
    #[inline(always)]
    pub(crate) fn note_gpu_work(&self) {
        self.note_gpu_commands(|| false);
    }

    /// Queues an enhanced barrier batch on this open list so back-to-back
    /// barriers with no intervening GPU work coalesce into one `Barrier` call.
    pub(crate) fn queue_barriers(
        &self,
        globals: &[crate::barriers::Global],
        textures: &[crate::barriers::Texture],
    ) {
        let mut pending = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
        if !pending.try_merge(globals, textures) {
            pending.record(&self.list7);
            pending.clear();
            let _ = pending.try_merge(globals, textures);
        }
        self.has_pending_barriers.store(true, Ordering::Relaxed);
    }

    /// Flushes any coalesced enhanced barriers onto `self.list7` before a GPU
    /// action, legacy barrier, timestamp query, or list close.
    #[inline(always)]
    pub(crate) fn flush_pending_barriers(&self) {
        if !self.has_pending_barriers.load(Ordering::Relaxed) {
            return;
        }
        self.flush_pending_barriers_slow();
    }

    #[cold]
    fn flush_pending_barriers_slow(&self) {
        if !self.has_pending_barriers.swap(false, Ordering::Relaxed) {
            return;
        }
        // As on a merge conflict, record synchronously while this list
        // owns the batch. Keep both Vec allocations for its next barrier.
        let mut pending = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
        pending.record(&self.list7);
        pending.clear();
    }

    /// Commands that cannot modify either twin can retain a synchronized depth region.
    #[inline(always)]
    pub(crate) fn note_gpu_commands(&self, preserves_twin: impl FnOnce() -> bool) {
        self.flush_pending_barriers();
        let work = self.gpu_work.load(Ordering::Relaxed);
        let next = work_after_command(work, preserves_twin);
        if next != work {
            self.gpu_work.store(next, Ordering::Relaxed);
            if work == GPU_TWIN_SYNCED && self.has_dirty(DIRTY_SYNCED_TWIN) {
                self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).clear();
            }
        }
    }

    /// A synchronization-only command recorded natively.
    pub(crate) fn note_gpu_barrier_work(&self) {
        self.note_gpu_commands(|| true);
    }

    pub(crate) fn invalidate_twin_contents(&self) {
        if self.gpu_work.load(Ordering::Relaxed) == GPU_TWIN_SYNCED {
            self.gpu_work.store(GPU_COMMANDS, Ordering::Relaxed);
        }
        if self.has_dirty(DIRTY_SYNCED_TWIN) {
            self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    /// Invalidates tracked depth/twin sync proofs touching `tex_raw` while
    /// preserving synchronized proofs of unrelated depth/twin pairs (`LARP_TWIN_VERSIONING`).
    pub(crate) fn invalidate_twin_for(&self, tex_raw: usize) {
        if !self.has_dirty(DIRTY_SYNCED_TWIN) {
            return;
        }
        let mut tracker = self.synced_twin.lock().unwrap_or_else(|e| e.into_inner());
        tracker.invalidate_resource(tex_raw);
        if tracker.is_empty() && self.gpu_work.load(Ordering::Relaxed) == GPU_TWIN_SYNCED {
            self.gpu_work.store(GPU_COMMANDS, Ordering::Relaxed);
        }
    }

    fn note_twin_write(&self, dest: usize) {
        self.note_gpu_commands(|| {
            self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).retain_after_write(dest, twin_versioning())
        });
    }

    /// Tracks a title barrier call while the list can still be folded.
    pub(crate) fn note_barriers(&self, globals: &[crate::barriers::Global], textures: &[crate::barriers::Texture]) {
        if self.gpu_work.load(Ordering::Relaxed) < GPU_COMMANDS {
            self.mark_dirty(DIRTY_BARRIER_BATCHES);
            self.barrier_batches
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(crate::barriers::Batch::new(globals, textures));
            self.gpu_work.store(GPU_BARRIERS, Ordering::Relaxed);
        }
    }

    /// Whether any GPU-observable command was recorded since the list opened.
    #[inline(always)]
    pub(crate) fn has_gpu_work(&self) -> bool {
        self.gpu_work.load(Ordering::Relaxed) != GPU_EMPTY
    }

    /// Keep native recordings for diagnostic command traces and for lists
    /// with work besides the recorded title barrier batches.
    fn fold_barriers(&self, enabled: bool, take: bool, merges: impl FnOnce() -> bool) -> Option<Vec<crate::barriers::Batch>> {
        if enabled && self.gpu_work.load(Ordering::Relaxed) == GPU_BARRIERS && merges() {
            self.zones.reset();
            let mut batches = self.barrier_batches.lock().unwrap_or_else(|e| e.into_inner());
            return Some(if take { std::mem::take(&mut *batches) } else { batches.clone() });
        }
        None
    }

    /// Bumps the list's indirect-argument invalidation epoch when a GPU
    /// command (barrier, dispatch, copy, clear, or foreign pass) may alter
    /// indirect argument buffers.
    #[inline(always)]
    pub(crate) fn bump_indirect_epoch(&self) {
        self.indirect_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// Current indirect-argument invalidation epoch for this recording.
    #[inline(always)]
    pub(crate) fn indirect_epoch(&self) -> u64 {
        self.indirect_epoch.load(Ordering::Relaxed)
    }

    #[cfg_attr(feature = "diagnostics", track_caller)]
    pub(crate) fn uses(&self, resource: crate::object::This, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) -> bool {
        let write = wanted & WRITE_STATES != 0;
        if write && twin_versioning() {
            // Preserve synchronized depth/twin pairs of unrelated resources;
            // only invalidate pairs that reference the written texture itself.
            self.note_gpu_commands(|| true);
            self.invalidate_twin_for(copy.texture.as_raw() as usize);
        } else {
            self.note_gpu_commands(|| !write);
        }
        let legal = legal_for(copy.flags(), wanted);
        let copy_ptr = std::sync::Arc::as_ptr(copy) as usize;
        let cacheable = !cfg!(feature = "diagnostics") && copy.rest().is_none() && !crate::copyback::writes(legal);
        let slot = used_lately_slot(copy_ptr);
        if cacheable
            && self.used_lately_copy[slot].load(Ordering::Relaxed) == copy_ptr
            && self.used_lately_wanted[slot].load(Ordering::Relaxed) == wanted
        {
            return false;
        }
        if copy.rest().is_some() {
            self.own_use(copy, wanted);
        }
        if crate::copyback::writes(legal) {
            self.deferred().wrote.entry(resource as usize).or_insert_with(|| copy.clone());
            // Diagnostics: a GPU writer of a texture whose lock writes go
            // into its host copy (`crate::texevents` `lock_written`).
            #[cfg(feature = "diagnostics")]
            copy.note_list_write();
        }
        // (By what the title asks: unordered access to a depth texture,
        // which its host copy's flags do not allow, writes its twin.)
        let class = use_class(wanted);
        let (before, _new) = {
            self.mark_dirty(DIRTY_NAMED);
            let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
            let n = named.entry(copy_ptr).or_insert_with(|| Named::of(copy));
            let before = std::mem::replace(&mut n.last, class);
            if before != class {
                n.seen = 0;
            }
            let new = n.seen & wanted != wanted || wanted == 0 && before != class;
            n.seen |= wanted;
            n.write |= write;
            if cacheable {
                self.used_lately_wanted[slot].store(wanted, Ordering::Relaxed);
                self.used_lately_copy[slot].store(copy_ptr, Ordering::Relaxed);
            } else {
                self.used_lately_copy[slot].store(0, Ordering::Relaxed);
            }
            (before, new)
        };
        // Diagnostics: what the title's barriers say of the texture where
        // the use stands. (Unordered access asked of a depth texture is
        // its twin's: the title has the texture in that layout all the
        // same.)
        #[cfg(feature = "diagnostics")]
        if _new && copy.rest().is_none() {
            const UNORDERED_ACCESS: u32 = 0x8;
            let needed = if wanted == UNORDERED_ACCESS { wanted } else { legal };
            crate::barriers::used(self, resource as usize, needed, std::panic::Location::caller());
        }
        if before == class {
            return false;
        }
        self.uses_changed.fetch_add(1, Ordering::Relaxed);
        // (A texture the list names first has no draw of the list that
        // made it readable.)
        if write && before != 0 {
            self.texture_writes.fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    /// How often a texture the list names went from another use to one
    /// that writes it (a target, unordered access, a copy or resolve
    /// destination, a clear): while it and [`HostList::id`] stand, what a
    /// draw did to make a texture readable for its shaders still holds
    /// (`crate::draw`'s `Seen`).
    pub(crate) fn texture_writes(&self) -> u64 {
        self.texture_writes.load(Ordering::Relaxed)
    }

    /// Notes that this list recorded a ray-tracing traversal read so cross-queue
    /// submissions carrying RT structure/positions writes are ordered against it.
    pub(crate) fn note_rt_read(&self) {
        self.rt_read.store(true, Ordering::Relaxed);
    }

    /// Notes that this list recorded a ray-tracing structure/positions write so
    /// cross-queue submissions carrying RT reads or writes are ordered against it,
    /// flushes any coalesced enhanced barriers, and marks native GPU work so the
    /// list is never skipped or barrier-folded at submission.
    pub(crate) fn note_rt_write(&self) {
        self.note_gpu_work();
        self.rt_write.store(true, Ordering::Relaxed);
    }

    /// The list's last use of `copy` ([`HostList::uses`]), if it has one:
    /// for the diagnostics that read a texture inside the list.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn last_use(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) -> Option<u32> {
        let named = self.named.lock().unwrap_or_else(|e| e.into_inner());
        named.get(&(std::sync::Arc::as_ptr(copy) as usize)).map(|n| n.last).filter(|&last| last != 0)
    }

    /// The list's number and how often the last use of a texture it names
    /// changed since: while the key is the same, the last use noted of
    /// every texture is the one noted when the key was read.
    pub(crate) fn uses_key(&self) -> (u64, u64) {
        (self.id(), self.uses_changed.load(Ordering::Relaxed))
    }

    /// A barrier of the title's just read for this list leaves the
    /// subresources `sub` of host texture `copy` in host layout `layout`
    /// (`crate::barriers` `title_groups`); `written`: the title writes
    /// the texture in the layout the entry goes to. Kept for the list's
    /// submission ([`HostList::layouts_submitted`]); the list names the
    /// texture for the order between the host queues ([`Touch`]), as
    /// written where the entry says so.
    pub(crate) fn stated(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, sub: [u32; 6], layout: u32, written: bool) {
        self.mark_dirty(DIRTY_NAMED | DIRTY_ENTRIES);
        {
            let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
            named.entry(std::sync::Arc::as_ptr(copy) as usize).or_insert_with(|| Named::of(copy)).write |= written;
        }
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).push((copy.clone(), sub, layout));
    }

    /// The list is submitted, in the title's order: its textures are in
    /// the layouts its barriers leave them in
    /// (`crate::resource::HostTexture::stated`).
    fn layouts_submitted(&self) {
        if !self.has_dirty(DIRTY_ENTRIES) {
            return;
        }
        for (copy, sub, layout) in self.entries.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            copy.stated(*sub, *layout);
        }
    }

    /// The host layout of flattened subresource `subresource` of `copy` at
    /// this point of the list's recording: the submitted layout with this
    /// list's own barrier entries covering `subresource` applied in order.
    pub(crate) fn layout_of_now(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        subresource: u32,
    ) -> Option<u32> {
        let initial = copy.layout_of(subresource)?;
        if !self.has_dirty(DIRTY_ENTRIES) {
            return Some(initial);
        }
        let shape = copy.shape();
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let relevant = entries.iter().filter_map(|(held, sub, stated)| {
            std::sync::Arc::ptr_eq(held, copy).then_some((*sub, *stated))
        });
        crate::barriers::resolve_subresource_layout(shape, initial, relevant, subresource)
    }

    /// A texture of the layer's own (`crate::resource::HostTexture::rest`)
    /// is about to be used in this list in a way that needs legacy state
    /// `wanted`: moved there from the state the list has it in, its resting
    /// state where that holds the use. [`HostList::own_back`] brings it
    /// back before the list closes, so every list finds it resting.
    fn own_use(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let Some(rest) = copy.rest() else { return };
        let wanted = legal_for(copy.flags(), wanted);
        let to = if wanted & !rest == 0 { rest } else { wanted };
        let from = {
            self.mark_dirty(DIRTY_AWAY);
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            let at = away.iter().position(|(c, _)| std::sync::Arc::ptr_eq(c, copy));
            let from = at.map_or(rest, |at| away[at].1);
            match at {
                _ if from == to => return,
                Some(at) if to == rest => drop(away.swap_remove(at)),
                Some(at) => away[at].1 = to,
                None => away.push((copy.clone(), to)),
            }
            from
        };
        let (from, to) = if self.compute {
            // Issue #206: never emit graphics-only states (e.g. PIXEL_SHADER_RESOURCE,
            // RENDER_TARGET, DEPTH_*) on a D3D12_COMMAND_LIST_TYPE_COMPUTE list.
            const COMPUTE_STATES: u32 = 0x1 | 0x8 | 0x40 | 0x200 | 0x400 | 0x800 | 0x40_0000;
            (from & COMPUTE_STATES, to & COMPUTE_STATES)
        } else {
            (from, to)
        };
        if from == to {
            return;
        }
        let barrier = transition(&copy.texture, D3D12_RESOURCE_STATES(from as i32), D3D12_RESOURCE_STATES(to as i32));
        self.note_gpu_barrier_work();
        // SAFETY: an open list and a live texture.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// Before the close: every texture of the layer's own the list has out
    /// of its resting state goes back to it ([`HostList::own_use`]).
    fn own_back(&self) {
        if !self.has_dirty(DIRTY_AWAY) {
            return;
        }
        const COMPUTE_STATES: u32 = 0x1 | 0x8 | 0x40 | 0x200 | 0x400 | 0x800 | 0x40_0000;
        let away = std::mem::take(&mut *self.away.lock().unwrap_or_else(|e| e.into_inner()));
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = away
            .iter()
            .filter_map(|(copy, state)| {
                let rest = copy.rest()?;
                let (from, to) = if self.compute {
                    (*state & COMPUTE_STATES, rest & COMPUTE_STATES)
                } else {
                    (*state, rest)
                };
                (from != to).then(|| {
                    transition(&copy.texture, D3D12_RESOURCE_STATES(from as i32), D3D12_RESOURCE_STATES(to as i32))
                })
            })
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live textures (`away`).
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// The list's commands name the twin of a depth texture (a view of it,
    /// a copy): held until the list is reset, whatever the title releases.
    pub(crate) fn holds_twin(&self, twin: &std::sync::Arc<crate::resource::Twin>) {
        self.mark_dirty(DIRTY_TWINS);
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).entry(std::sync::Arc::as_ptr(twin) as usize).or_insert_with(|| twin.clone());
    }

    /// Records the copy of the subresources `sub` of depth texture `depth`
    /// into its colour twin (`colour`) or of the twin's into the depth
    /// texture, the depth texture in the common layout
    /// (`crate::barriers`); the twin from its resting state and back.
    /// False if the pair already matches, or for ranges of a texture with
    /// a stencil plane (whose planes are copied whole).
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
        colour: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        if twin.through.is_some() {
            static PARTIAL: OnceLock<bool> = OnceLock::new();
            if sub != crate::barriers::WHOLE && !*PARTIAL.get_or_init(|| opt_flag("LARP_PLANE_RANGES")) {
                return false;
            }
            let Some(range) = plane_range(sub, depth.shape()) else { return false };
            if range[4] + range[5] == 1 {
                if colour || twin.plane.is_none() { return false; }
                self.note_twin_write(depth.texture.as_raw() as usize);
                self.holds_twin(twin);
                self.mark_dirty(DIRTY_NAMED);
                self.named.lock().unwrap_or_else(|e| e.into_inner())
                    .entry(std::sync::Arc::as_ptr(depth) as usize)
                    .or_insert_with(|| Named::of(depth)).write = true;
                return true;
            }
        }
        let sync = TwinSync::for_copy(
            depth.texture.as_raw() as usize,
            twin.colour.texture.as_raw() as usize,
            sub,
            depth.shape(),
            twin.plane.is_some(),
        );
        let mut known = sync;
        let mut requested = sub;
        if let Some(next) = sync
            && self.gpu_work.load(Ordering::Relaxed) == GPU_TWIN_SYNCED
        {
            static TRIM: OnceLock<bool> = OnceLock::new();
            let allow_strip = twin.through.is_none()
                && depth.shape()[2] == 1
                && *TRIM.get_or_init(|| opt_flag("LARP_TWIN_STRIPS"));
            let tracker = self.synced_twin.lock().unwrap_or_else(|e| e.into_inner());
            if tracker.covers(next) {
                return false;
            }
            if allow_strip
                && let Some((union, strip)) = tracker.extend(next)
            {
                known = Some(union);
                requested = strip;
            }
        }
        // Invalidate only proofs that mention the destination. This also
        // handles an untrackable copy or a pair sharing one resource.
        let dest = if colour { &twin.colour.texture } else { &depth.texture };
        self.note_twin_write(dest.as_raw() as usize);
        self.holds_twin(twin);
        if !colour {
            self.mark_dirty(DIRTY_NAMED);
            let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
            named.entry(std::sync::Arc::as_ptr(depth) as usize).or_insert_with(|| Named::of(depth)).write = true;
        }
        crate::cardzones::own(self, "layer: depth textures and their twins");
        self.own_use(&twin.colour, if colour { COPY_DEST } else { COPY_SOURCE });
        let sub = if requested == sub && sync.is_some_and(|range| range.is_whole(depth.shape())) {
            crate::barriers::WHOLE
        } else {
            requested
        };
        let copied = record_twin_copy(&self.list, depth, twin, sub, colour);
        self.own_use(&twin.colour, UNORDERED_ACCESS);
        if copied
            && let Some(entry) = known
        {
            self.mark_dirty(DIRTY_SYNCED_TWIN);
            let mut tracker = self.synced_twin.lock().unwrap_or_else(|e| e.into_inner());
            tracker.record(entry);
            self.gpu_work.store(GPU_TWIN_SYNCED, Ordering::Relaxed);
        }
        true
    }

    /// Behind a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` into UNORDERED_ACCESS: its twin, which the
    /// shaders write and read from here, is given what the texture holds.
    pub(crate) fn twin_in(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        if self.twin_copy(depth, twin, sub, true) {
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_IN, 1);
        }
    }

    /// Ahead of a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` out of UNORDERED_ACCESS: the texture is
    /// given what the shaders wrote to its twin. A depth plane's twin is
    /// drawn into the plane by a pass ([`record_plane_pass`]), outside the
    /// title's occlusion queries, the whole texture taken to
    /// DEPTH_STENCIL_WRITE for it and back; the pass leaves the list with
    /// its own state, which the next draw or dispatch replaces with the
    /// title's before it sets anything ([`HostList::pass_state_left`]).
    pub(crate) fn twin_out(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        if !self.twin_copy(depth, twin, sub, false) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        crate::barriers::stats::add(crate::barriers::stats::TWINS_OUT, 1);
        let Some(plane) = &twin.plane else { return };
        let Some(range) = plane_range(sub, depth.shape()) else { return };
        if range[4] != 0 { return; }
        if self.compute {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!("depth twin plane pass skipped on a compute command list (said once)");
            });
            return;
        }
        crate::query::outside(self, || {
            let [mut write, mut back] = crate::barriers::depth_written(depth);
            if sub != crate::barriers::WHOLE {
                write.sub = range;
                back.sub = range;
            }
            crate::barriers::record_textures(&self.list, &[write]);
            self.own_use(plane, PIXEL_SHADER_RESOURCE);
            record_plane_pass(range, &self.list, &depth.texture, &plane.texture);
            self.own_use(plane, UNORDERED_ACCESS);
            crate::barriers::record_textures(&self.list, &[back]);
        });
        self.pass_state.store(true, Ordering::Relaxed);
    }

    /// Before a draw or dispatch sets anything on the list: whether the
    /// list holds the state of the pass that draws a depth plane's twin
    /// into the plane ([`HostList::twin_out`]), which the caller replaces
    /// with the title's.
    pub(crate) fn pass_state_left(&self) -> bool {
        self.pass_state.load(Ordering::Relaxed) && self.pass_state.swap(false, Ordering::Relaxed)
    }

    /// At submission, take this list's card fills and note what they read.
    fn prelude_fills(&self, noted: &mut PreludeNotes) -> Vec<CardFill> {
        if !self.has_dirty(DIRTY_CARD_FILLS) {
            return Vec::new();
        }
        let fills = std::mem::take(&mut *self.card_fills.lock().unwrap_or_else(|e| e.into_inner()));
        noted.read.extend(fills.iter().map(|(_, _, shadow, _, _)| std::sync::Arc::as_ptr(shadow) as usize));
        if !fills.is_empty() {
            FILL_LATE[5].fetch_add(1, Ordering::Relaxed);
        }
        fills
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                self.flush_pending_barriers();
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            self.marker(what, range);
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// In a build without diagnostics, with device-removed data on: notes
    /// the program the title's draw or dispatch about to be recorded runs
    /// (`what`: its kind and the pipeline's name), as [`HostList::note_op`]
    /// notes the whole command in a diagnostics build. Called where that
    /// is, so the report reads the two alike; with nothing else noted, a
    /// command of the layer's own has no marker before it.
    #[cfg(not(feature = "diagnostics"))]
    pub(crate) fn note_program(&self, what: impl FnOnce() -> String) {
        if dred_on() {
            self.marker(what(), None);
        }
    }

    /// A marker command with `what` as its text, and the text kept in the
    /// order recorded: the runtime's history of a list has the marker
    /// commands and not their texts, so the k-th marker is the k-th note.
    fn marker(&self, what: String, range: Option<(u64, u64)>) {
        let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
        const UNICODE: u32 = 0;
        // SAFETY: an open list; the marker is copied when recorded.
        unsafe {
            self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
        };
        self.mark_dirty(DIRTY_NOTES);
        self.notes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((what, range));
    }

    /// A submission takes this host list for a title list holding `repeat`.
    pub(crate) fn mark(&self, repeat: Repeat) {
        let bits = u8::from(repeat.syncs) | (u8::from(repeat.again) << 1) | (u8::from(repeat.worked) << 2);
        self.repeat.store(bits, Ordering::Relaxed);
    }

    /// What [`HostList::mark`] was told.
    fn repeat(&self) -> Repeat {
        let bits = self.repeat.load(Ordering::Relaxed);
        Repeat { syncs: bits & 1 != 0, again: bits & 2 != 0, worked: bits & 4 != 0 }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or name a texture), no barrier
    /// of a texture, no bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        if self.has_gpu_work() {
            return false;
        }
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.copies_held.is_empty()
                && deferred.held.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.at_close.is_empty())
            {
                return false;
            }
        }
        !self.has_dirty(DIRTY_NAMED) || self.named.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes a pipeline the list binds (zero-alloc `Arc<str>` push; callers
    /// deduplicate per list via `State::noted_pipelines`).
    pub(crate) fn used_pipeline(&self, name: &std::sync::Arc<str>) {
        self.mark_dirty(DIRTY_PIPELINES);
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).push(std::sync::Arc::clone(name));
    }

    /// Notes a static layer pipeline label on the list.
    pub(crate) fn used_pipeline_static(&self, name: &'static str) {
        self.mark_dirty(DIRTY_PIPELINES);
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.iter().any(|s| s.as_ref() == name) {
            pipelines.push(std::sync::Arc::from(name));
        }
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    ///
    /// Each copy is done at submission through the kernel, which reports a
    /// page that is not there instead of faulting (`copy_mapped`), tells
    /// the write watch and the guards, and ends the refreshes gathered so
    /// far: a call into the kernel for some 480 bytes, 14,042 times a frame
    /// in one run (6.8 MB; "moves 19 ms" with the refreshes' own reads).
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize, from: StepFrom) {
        let mut deferred = self.deferred();
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len, from));
        deferred.refreshed.clear();
        self.refresh_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// `len` bytes of the host copy `shadow` from title
    /// address `address`, copied on the card where the list stands into its
    /// device-local constants buffer: the GPU address of the bytes there (on
    /// 256 bytes, for a constant buffer view), or `None` (no buffer, no room).
    ///
    /// A fill of upload memory reads title memory on the CPU at submission,
    /// and a submission whose fill reads what a flight's shaders write waits
    /// for the flight to land (52-80 ms a frame in the world, one table
    /// constant buffer of 512 bytes). Read on the card, behind the flight (on
    /// the same host queue by its order, on the other by a wait for what the
    /// list's copies on the card read, [`meet`]), those bytes are what the
    /// shaders wrote without the wait; title writes to them reach the copy
    /// first, through its refresh.
    pub(crate) fn card_constants(&self, shadow: &crate::shadow::Shadow, address: u64, len: u64) -> Option<u64> {
        let (buffer, at) = self.card_constants_at(shadow, address, len)?;
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() } + at)
    }

    /// [`Self::card_constants`], as the buffer and the byte in it (on 256
    /// bytes) the copy is at: what a raw view of the bytes is made from (a
    /// table's constants, `crate::draw`).
    pub(crate) fn card_constants_at(
        &self,
        shadow: &crate::shadow::Shadow,
        address: u64,
        len: u64,
    ) -> Option<(ID3D12Resource, u64)> {
        let host = host()?;
        let offset = shadow.offset_in(address)?;
        if len == 0 || shadow.left(address) < len {
            return None;
        }
        let room = len.next_multiple_of(256);
        self.mark_dirty(DIRTY_CARD_CONSTANTS | DIRTY_CARD_READS);
        let mut c = self.card_constants.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, at, was_readable) = c.alloc(host, room)?;
        let buffer = buffer.clone();
        // Only the private Pool::Bind slab is written, never a depth twin.
        self.note_gpu_commands(|| true);
        // SAFETY: an open list; both buffers are live and the ranges inside
        // them (checked above).
        unsafe {
            crate::barriers::card_copy_before(self, Some(&shadow.buffer), &buffer, was_readable);
            self.list.CopyBufferRegion(&buffer, at, &shadow.buffer, offset, len);
            crate::barriers::card_copy_after(self, Some(&shadow.buffer), &buffer);
            c.readable = true;
            self.card_reads.lock().unwrap_or_else(|e| e.into_inner()).push((
                std::ptr::from_ref(shadow) as usize,
                address as usize,
                (address + len) as usize,
            ));
            Some((buffer, at))
        }
    }

    /// Copies `copy_len` bytes from `shadow` at `address` into the list's
    /// globally pooled 256-byte-aligned `card_constants` slab and zero-pads the
    /// tail up to `need` bytes (`need <= 65536`), returning the GPU VA (`bias = 0`).
    pub(crate) fn card_srv_padded(
        &self,
        shadow: &crate::shadow::Shadow,
        address: u64,
        copy_len: u64,
        need: u64,
    ) -> Option<u64> {
        let host = host()?;
        if need == 0 || need > 0x1_0000 || copy_len > need {
            return None;
        }
        let offset = if copy_len > 0 {
            let off = shadow.offset_in(address)?;
            if shadow.left(address) < copy_len {
                return None;
            }
            off
        } else {
            0
        };
        // The draw cache already keys padded reads on refresh and GPU write
        // epochs. Each miss must take a fresh snapshot, even at the same VA.
        let pad_len = need - copy_len;
        let zeros_src = if pad_len > 0 {
            Some(zeros_copy_source(host)?)
        } else {
            None
        };
        let room = need.next_multiple_of(256);
        self.mark_dirty(DIRTY_CARD_CONSTANTS | DIRTY_CARD_READS);
        let mut c = self.card_constants.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, at, was_readable) = c.alloc(host, room)?;
        let buffer = buffer.clone();
        let src = (copy_len > 0).then_some(&shadow.buffer);
        // Both the copy and its zero fill write only the private Pool::Bind slab.
        self.note_gpu_commands(|| true);
        // SAFETY: an open list; all buffer ranges verified above.
        unsafe {
            crate::barriers::card_copy_before(self, src, &buffer, was_readable);
            if copy_len > 0 {
                self.list.CopyBufferRegion(&buffer, at, &shadow.buffer, offset, copy_len);
            }
            if let Some(zsrc) = zeros_src {
                self.list.CopyBufferRegion(&buffer, at + copy_len, zsrc, 0, pad_len);
            }
            crate::barriers::card_copy_after(self, src, &buffer);
            c.readable = true;
            if copy_len > 0 {
                self.card_reads.lock().unwrap_or_else(|e| e.into_inner()).push((
                    std::ptr::from_ref(shadow) as usize,
                    address as usize,
                    (address + copy_len) as usize,
                ));
            }
            Some(buffer.GetGPUVirtualAddress() + at)
        }
    }

    /// [`copy_late`], at a title buffer copy the submission's plan takes to
    /// the card: both copies' ranges brought up to date, the destination's
    /// declared written by this submission, and the copy recorded for the
    /// list's prelude.
    fn copy_on_card(
        &self,
        source: &std::sync::Arc<crate::shadow::Shadow>,
        dest: &std::sync::Arc<crate::shadow::Shadow>,
        dst: usize,
        src: usize,
        len: usize,
        batch: &mut Batch,
    ) {
        let (Some(from), Some(to)) = (source.offset_in(src as u64), dest.offset_in(dst as u64)) else {
            return;
        };
        // The source's title bytes around what the flights' shaders write.
        batch.add(source, src, len, Ask::sized(Who::Fill, len as u64));
        // The destination as title memory has it, then declared written:
        // what changes there is found after the flight and put back, as
        // for a shader's write (`Step::GpuWrite`).
        batch.add(dest, dst, len, Ask::sized(Who::Fill, len as u64));
        batch.flush_one(dest);
        {
            let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
            dest.writing(dst, len);
        }
        self.mark_dirty(DIRTY_CARD_DECLARED);
        self.card_declared.lock().unwrap_or_else(|e| e.into_inner()).push((dest.clone(), dst, len));
        batch.card_copies.push(CardCopy {
            src: source.clone(),
            from,
            dst: dest.clone(),
            to,
            len: len as u64,
        });
    }

    /// The scratch chunk of this list in a GPU upload heap that holds
    /// `[dst, dst + len)`, and the offset there ([`fill_late`]).
    fn fill_chunk(&self, dst: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
        if !self.has_dirty(DIRTY_SCRATCH) {
            return None;
        }
        let s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        s.chunks
            .iter()
            .find(|(c, size)| c.card && c.data <= dst && dst + len <= c.data + *size as usize)
            .map(|(c, _)| (c.buffer.clone(), (dst - c.data) as u64))
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    /// (Or at the list's close, on the recording thread, for a table's
    /// constant view whose source is in the transient pool:
    /// `crate::fillclose`.)
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize, from: StepFrom) {
        // A piece's address is not memory: its system copy is read
        // (`crate::pieces`).
        let src = crate::pieces::readable(src as u64, len as u64, crate::pieces::Reader::Fill) as *const u8;
        let mut deferred = self.deferred();
        if deferred.at_close.hold(dst as usize, src as usize, len, from) {
            return;
        }
        deferred.copies.push(Step::Fill(dst as usize, src as usize, len, from));
    }

    /// Diagnostics: a bind of `pipeline` names `size` bytes of constants at
    /// title address `address` that the card reads in the heap view
    /// (`crate::constcheck`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn heap_constants(&self, address: u64, size: u32, pipeline: usize) {
        self.deferred().heap_constants.note(address, size, pipeline);
    }

    /// Diagnostics, with the fed heap's check: a bind reads `len` bytes at
    /// title address `address` of the fed heap (`crate::heapfeed::Reads`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn fed_read(&self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        self.deferred().fed_reads.note(address, len, ask);
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: Ask,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len, ask));
        }
    }

    /// Runs `f` with a [`DeferredRefreshBatch`] holding `self`'s deferred lock once.
    pub(crate) fn defer_refresh_batch(&self, f: impl FnOnce(&mut DeferredRefreshBatch<'_>)) {
        let mut deferred = self.deferred();
        let mut batch = DeferredRefreshBatch { deferred: &mut deferred, held_lately: &self.held_lately };
        f(&mut batch);
    }

    /// Brings exactly `[address, address + len)` of a buffer's host copy up
    /// to date when the list is submitted, copied whole (`Step::Exact`),
    /// once per range until a title copy intervenes; keeps the copy alive
    /// until the list is reset.
    pub(crate) fn defer_exact(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: Ask,
    ) {
        let mut deferred = self.deferred();
        // Apart from a plain refresh of the same range.
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len | 1 << 63);
        if deferred.refreshed.insert(key) {
            deferred.copies.push(Step::Exact(shadow.clone(), address, len, ask));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
        deferred.note_gpu_write(address, len);
        self.mark_dirty(DIRTY_GPU_WRITES);
    }

    /// A submission-time fill precedes these GPU writes. Ordinary Step::Copy
    /// destinations are already ordered with fills at submission.
    pub(crate) fn defers_gpu_write(&self, address: usize, len: usize) -> bool {
        self.has_dirty(DIRTY_GPU_WRITES)
            && touches(&self.deferred().gpu_writes, address, address.saturating_add(len))
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// For `crate::copyback`: the textures the list moved into a write
    /// state since its reset, by resource, with their host copies.
    pub(crate) fn wrote(&self) -> Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)> {
        self.deferred().wrote.iter().map(|(&k, c)| (k, c.clone())).collect()
    }

    /// Opens the fallback when the final fence group has no open title list.
    pub(crate) fn open_behind(&self) -> Option<SubmissionTail<'_>> {
        let list = self.behind.get_or_init(|| host().and_then(|h| h.copy_back_list(self.compute))).as_ref()?;
        if let Err(e) = self.open_side(LEASE_BEHIND, list) {
            fail(format_args!("a host list of texture copies back did not open ({e})"));
        }
        Some(SubmissionTail::CopyBack(self, list))
    }

    fn close_behind(&self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: this submission opened the list and owns the recording.
        if let Err(e) = unsafe { list.Close() } {
            fail(format_args!("the submission's trailing maintenance list did not close ({e})"));
        }
        self.closed_side(LEASE_BEHIND);
    }

    /// For `crate::copyback`: copies into textures' readback buffers
    /// recorded behind this submission of the list, counted once it has run
    /// (`read_backs`).
    pub(crate) fn defer_texture_backs(&self, backs: Vec<crate::copyback::Back>) {
        self.deferred().texture_backs.extend(backs);
    }

    /// For `crate::copyback`: the list declares `[address, address + len)`
    /// of the readback object whose copy is `shadow` written (shader
    /// writes, a copy into it): copied back behind its submission.
    pub(crate) fn note_readback(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address.saturating_add(len);
        if address == end {
            return;
        }
        let mut d = self.deferred();
        match d.readbacks.iter_mut().find(|writes| std::sync::Arc::ptr_eq(&writes.shadow, shadow)) {
            Some(writes) => writes.insert(address, end),
            None => {
                d.readbacks.push(crate::copyback::readbacks::Writes {
                    shadow: shadow.clone(),
                    ranges: vec![(address, end)],
                });
            }
        }
    }

    /// For `crate::copyback`: the readback objects' ranges the list
    /// declared written since its reset ([`HostList::note_readback`]).
    pub(crate) fn readback_writes(&self) -> Vec<crate::copyback::readbacks::Writes> {
        self.deferred().readbacks.clone()
    }

    /// For `crate::copyback`: copies of readback objects recorded behind
    /// this submission of the list, landed once it has run (`read_backs`).
    pub(crate) fn defer_readback_backs(&self, backs: Vec<crate::copyback::readbacks::Back>) {
        self.deferred().readback_backs.extend(backs);
    }

    #[cfg(test)]
    pub(crate) fn land_readbacks_for_test(&self) {
        read_backs(self);
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// The list ends at a bottom-of-pipe value write a queue may wait for
    /// (`crate::list`'s cut there): its submission signals the host queue's
    /// fence behind it, and the write counts from that signal.
    pub(crate) fn end_at_write(&self) {
        self.deferred().ends_at_write = true;
    }

    /// Whether [`HostList::end_at_write`] was said since the list's reset.
    pub(crate) fn ends_at_write(&self) -> bool {
        self.deferred().ends_at_write
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.upload_buffer(Pool::Upload, size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        self.scratch_at(len, false, 256).map(|(_, gpu, data)| (gpu, data))
    }

    /// As [`Self::scratch`], for a view of the bytes: the buffer they are
    /// in and their offset there, the host GPU address and the CPU pointer.
    ///
    /// The buffer is lent, not counted (no AddRef, and no Release when the
    /// caller is done: a count every recording thread's binds changed
    /// under vkd3d-proton). The list holds it until it is reset or released
    /// (`HostList::clear`: its chunks given back, its uploads let go), and
    /// that is done only with the list closed after its submissions ran,
    /// never while a recording call holds the list: within the caller's
    /// recording call the buffer lives. A caller that keeps it past that
    /// takes a count of its own (`InterfaceRef::to_owned`).
    #[allow(clippy::type_complexity)]
    pub(crate) fn scratch_view(&self, len: u64) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64, u64, *mut u8)> {
        let (place, gpu, data) = self.scratch_at(len, true, 256)?;
        let (buffer, offset) = place?;
        Some((buffer, offset, gpu, data))
    }

    /// Compact 16-byte aligned scratch allocation for raw `u32` table lists
    /// read through a whole-chunk `ByteAddressBuffer` SRV (`State::place`).
    /// Cuts scratch consumption for small 1–16 word table lists by up to 16×,
    /// keeping a command list's tables in one chunk and avoiding cross-chunk copies.
    #[allow(clippy::type_complexity)]
    pub(crate) fn scratch_words(&self, words: usize) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64, u64, *mut u8)> {
        let (place, gpu, data) = self.scratch_at(words as u64 * 4, true, 16)?;
        let (buffer, offset) = place?;
        Some((buffer, offset, gpu, data))
    }

    /// [`Self::scratch`]; with `place`, also the buffer, lent as
    /// [`Self::scratch_view`] says, and the offset in it.
    #[allow(clippy::type_complexity)]
    fn scratch_at(&self, len: u64, place: bool, align: u64) -> Option<(Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64)>, u64, *mut u8)> {
        // SAFETY: a buffer the list holds until its reset or release, which
        // a recording call that borrows the list does not see happen
        // ([`Self::scratch_view`]).
        let lent = |buffer: &ID3D12Resource| unsafe {
            windows::core::InterfaceRef::from_raw(std::ptr::NonNull::new_unchecked(buffer.as_raw()))
        };
        let host = host()?;
        self.mark_dirty(DIRTY_SCRATCH);
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(align);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = scratch_buffer(host, len.next_multiple_of(256))?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let place = place.then(|| (lent(&buffer), 0));
            self.deferred().hold_upload(buffer, len);
            return Some((place, gpu, data));
        }
        // Align `s.used` up to `align` when a 256-byte allocation follows a 16-byte one.
        let mut at = s.used.next_multiple_of(align);
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && at + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
            at = 0;
        }
        if s.current == s.chunks.len() {
            let size = if s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
            at = 0;
        }
        let (data, gpu) = (s.chunks[s.current].0.data, s.chunks[s.current].0.gpu);
        s.used = at + len;
        let place = place.then(|| (lent(&s.chunks[s.current].0.buffer), at));
        Some((place, gpu + at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        self.budget_with_notes(cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::DEBUG))
    }

    fn budget_with_notes(&self, notes: bool) -> Option<u64> {
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        // The clamp reads and updates this budget entirely on the GPU.
        // Only the per-frame debug reports consume the copy in mapped RAM.
        // Keep a list on its mapped path once it has started collecting notes.
        if let Some(card) = card
            && !notes
            && self.budget.get().is_none()
        {
            let mut deferred = self.deferred();
            if !deferred.budget_zeroed {
                deferred.budget_zeroed = true;
                drop(deferred);
                self.zero_card_budget(card);
            }
            // SAFETY: the card buffer lives for the lifetime of this list.
            return Some(unsafe { card.GetGPUVirtualAddress() });
        }
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(Pool::Bind, 256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                // Word 0: the budget the last run spent (with the card's
                // copy, as the list's end copied it here).
                let spent = u64::from(words.read_volatile());
                BUDGET_SPENT[0].fetch_max(spent, Ordering::Relaxed);
                if spent >= u64::from(crate::indirect::BUDGET) {
                    BUDGET_SPENT[1].fetch_add(1, Ordering::Relaxed);
                }
                for (k, note) in CLAMP_NOTES.iter().enumerate() {
                    note.fetch_add(u64::from(words.add(5 + k).read_volatile()), Ordering::Relaxed);
                }
                #[cfg(feature = "diagnostics")]
                {
                    GATHER_ASKED[0].fetch_max(u64::from(words.add(3).read_volatile()), Ordering::Relaxed);
                    GATHER_ASKED[1].fetch_add(u64::from(words.add(4).read_volatile()), Ordering::Relaxed);
                    // Words 7 through 9 check records executed as made (indirect::record_check).
                    let asked = &crate::indirect::EXEMPT_ASKED;
                    asked[0].fetch_add(u64::from(words.add(7).read_volatile()), Ordering::Relaxed);
                    asked[1].fetch_max(u64::from(words.add(8).read_volatile()), Ordering::Relaxed);
                    asked[2].fetch_max(u64::from(words.add(9).read_volatile()), Ordering::Relaxed);
                }
                for k in 0..10 {
                    words.add(k).write_volatile(0);
                }
            })));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() })
    }

    /// The budget's words in the card's own memory, if the list can zero
    /// them itself (`WriteBufferImmediate`). The clamp charges them with
    /// atomics, at least two in a row for every clamp; in mapped memory on
    /// a card of its own each of them crosses the bus.
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.uav_buffer(Pool::Bind, 256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        self.flush_pending_barriers();
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8, 12, 16, 20, 24, 28, 32, 36].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget, return it to common for reuse. Only a list collecting
    /// diagnostics needs to stage the counters for the next submission.
    fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let Some(Some(card)) = self.card_budget.get() else {
            return;
        };
        self.note_gpu_work();
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            let Some(Some((mapped, _))) = self.budget.get() else {
                self.list.ResourceBarrier(&[transition(
                    card,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
                return;
            };
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            // The budget spent too, for the frame line (`BUDGET_SPENT`).
            self.list.CopyBufferRegion(mapped, 0, card, 0, 40);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        // A piece of a heap of ours (`crate::heaps`): a clamp writes a place
        // of it before the execution it is for fetches there.
        let host = host()?;
        let buffer = crate::heaps::buffer(
            &host.device,
            crate::heaps::Kind::Card,
            Pool::Bind,
            alloc,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )
        .or_else(|| host.uav_buffer(Pool::Bind, alloc))?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// A place of `size` bytes in the list's indirect scratch buffer
    /// ([`HostList::indirect_scratch`]) that no earlier clamp of this
    /// recording wrote: from where the last one's ended, in a bigger buffer
    /// when the one in use is full (nothing of this recording read that
    /// one). A clamp's write is ordered after nothing, so it must not land
    /// where an earlier execution of the list fetches. The buffer and the
    /// offset.
    pub(crate) fn indirect_slot(&self, size: u64) -> Option<(ID3D12Resource, u64)> {
        let at = self.deferred().indirect_used;
        let buffer = self.indirect_scratch(at.checked_add(size)?)?;
        self.deferred().indirect_used = at + size;
        Some((buffer, at))
    }

    /// The list uses the buffer object `object` (`crate::bufobj`) while a
    /// write lock on it is open: noted once per object, and counted.
    /// Whether this was the list's first such use of it.
    pub(crate) fn note_open_use(&self, object: &std::sync::Arc<crate::bufobj::Object>) -> bool {
        let mut d = self.deferred();
        if d.open_uses.iter().any(|o| std::sync::Arc::ptr_eq(o, object)) {
            return false;
        }
        d.open_uses.push(object.clone());
        drop(d);
        #[cfg(feature = "diagnostics")]
        crate::bufobj::used_open(object);
        true
    }

    /// Diagnostics (the repeat check): whether the list noted a use of
    /// `object` under an open write lock ([`HostList::note_open_use`]) not
    /// yet taken.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn noted_open_use(&self, object: &std::sync::Arc<crate::bufobj::Object>) -> bool {
        self.deferred().open_uses.iter().any(|o| std::sync::Arc::ptr_eq(o, object))
    }

    /// The buffer objects noted by [`HostList::note_open_use`] since the
    /// reset, taken (at the list's submission).
    pub(crate) fn take_open_uses(&self) -> Vec<std::sync::Arc<crate::bufobj::Object>> {
        std::mem::take(&mut self.deferred().open_uses)
    }

    /// What the list's refreshes are at: its number and how often
    /// `refreshed` was emptied since. While the key is the same, a refresh
    /// the list asked for is in `refreshed`.
    pub(crate) fn refresh_key(&self) -> (u64, u64) {
        (self.id(), self.refresh_epoch.load(Ordering::Relaxed))
    }

    /// Diagnostics (the repeat check): whether the list asked a refresh of
    /// `len` bytes at `address` of `shadow` since `refreshed` was last
    /// emptied.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) -> bool {
        self.deferred().refreshed.contains(&(std::sync::Arc::as_ptr(shadow) as usize, address, len))
    }

    /// Holds host copy `shadow` (one whose card buffer is the layer's,
    /// `crate::shadow::Shadow::only_held`) until the list is reset, once
    /// however often it is asked: the copy holds its buffer, and the
    /// submission's plan counts it as read by the list. Whether this was
    /// the list's first hold of it. A copy asked again while it is at its
    /// place in `held_lately` takes no lock (a table's entries ask once per
    /// list and view, `crate::draw`'s `Seen`; root views, vertex buffers
    /// and the heap pass ask at their every use).
    pub(crate) fn hold_copy(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        let lately = &self.held_lately[held_lately_set(copy)];
        let first = if lately.contains(copy) {
            false
        } else {
            let mut deferred = self.deferred();
            let first = match deferred.copies_held.entry(copy) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(shadow.clone());
                    true
                }
                std::collections::hash_map::Entry::Occupied(_) => false,
            };
            lately.remember(copy);
            first
        };
        #[cfg(feature = "diagnostics")]
        {
            use crate::descriptor::host::drawstat;
            drawstat::add(if first { drawstat::COPIES_HELD } else { drawstat::COPIES_HELD_AGAIN }, 1);
        }
        first
    }

    /// Diagnostics (the repeat check): whether the list holds `shadow`.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds_copy(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        self.deferred().copies_held.contains_key(&(std::sync::Arc::as_ptr(shadow) as usize))
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        let mut deferred = self.deferred();
        // Once per list: a pipeline and its root signature are named at
        // every change of pipeline, and one hold keeps them.
        if deferred.kept_ids.insert(object.as_raw() as usize)
            && let Ok(object) = object.cast::<windows::core::IUnknown>()
        {
            deferred.kept.push(object);
        }
    }

    /// Flushes a recording state's deduplicated COM holds into `deferred` under a
    /// single mutex acquisition, draining `kept` in place to keep its capacity.
    pub(crate) fn keep_batch(&self, kept: &mut Vec<crate::draw::KeptUnk>) {
        if kept.is_empty() {
            return;
        }
        let mut deferred = self.deferred();
        deferred.kept.reserve(kept.len());
        for crate::draw::KeptUnk(id, obj) in kept.drain(..) {
            if deferred.kept_ids.insert(id) {
                deferred.kept.push(obj);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn kept_for_test(&self, object: &impl Interface) -> bool {
        self.deferred().kept_ids.contains(&(object.as_raw() as usize))
    }

    /// Whether this is the list's first sight of `id` since its reset: the
    /// address of a thing alive that the list then holds as one
    /// ([`HostList::hold`]), among the objects' own ([`HostList::keep`]).
    pub(crate) fn first(&self, id: usize) -> bool {
        self.deferred().kept_ids.insert(id)
    }

    /// Keeps `thing` until the list is reset (after it has run, or without
    /// running).
    pub(crate) fn hold(&self, thing: Box<dyn std::any::Any + Send>) {
        self.deferred().held.push(thing);
    }

    /// The title's occlusion queries on the list (`crate::query`).
    pub(crate) fn queries(&self) -> &crate::query::OnList {
        &self.queries
    }

    /// The list's number since its last reset ([`HostList::id`]).
    pub(crate) fn id(&self) -> u64 {
        self.id.load(Ordering::Relaxed)
    }

    /// What `crate::barriers` keeps of the list's draws and barrier calls.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn barrier_marks(&self) -> std::sync::MutexGuard<'_, crate::barriers::Marks> {
        self.barrier_marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.refreshed.clear();
        self.refresh_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// As [`HostList::defer_host`], recording the title-memory range
    /// `[src, src + len)` read by `work` so late-wait / relay waits for
    /// in-flight writes to that range.
    pub(crate) fn defer_host_read(&self, src: *const u8, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred()
            .copies
            .push(Step::HostRead(src as usize, len, Box::new(work)));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    fn run_deferred(&self, batch: &mut Batch) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        let _zone = larp_tracy::zone!("steps of a list");
        #[cfg(feature = "diagnostics")]
        crate::texlevels::submitted(std::ptr::from_ref(self) as usize, started());
        {
            let mut deferred = self.deferred();
            // Fills held for a close that did not come; with the check,
            // those done at the close against their sources now.
            deferred.at_close.run(false);
            #[cfg(feature = "diagnostics")]
            deferred.at_close.check();
            // Diagnostics: the constants read in the heap view, as a fill
            // done now would copy them.
            #[cfg(feature = "diagnostics")]
            deferred.heap_constants.take();
            // Diagnostics, with the fed heap's check: what the list reads in
            // the fed heap against what went up, before this submission's
            // copies are sent.
            #[cfg(feature = "diagnostics")]
            deferred.fed_reads.check();
        }
        // Diagnostics: the pass recorder's executions on the list get their
        // submission (`crate::passrec`).
        #[cfg(feature = "diagnostics")]
        crate::passrec::submitted(self);
        if self.has_dirty(DIRTY_CARD_DECLARED) {
            self.card_declared.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.has_dirty(DIRTY_CARD_CLOSED) {
            self.card_closed.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        for step in &self.deferred().copies {
            // The profiler's zone of the step, by kind (fine zones).
            let _zone = if larp_tracy::fine() {
                use larp_tracy::location as at;
                larp_tracy::Zone::at(match step {
                    Step::Copy(..) => at!("step: title buffer copy"),
                    Step::Fill(..) => at!("step: fill of upload memory"),
                    Step::Refresh(..) => at!("step: refresh"),
                    Step::Exact(..) => at!("step: exact refresh"),
                    Step::Run(_) => at!("step: work that may write title memory"),
                    Step::Host(_) | Step::HostRead(..) => at!("step: host work"),
                    Step::GpuWrite(..) => at!("step: shader writes declared"),
                })
            } else {
                larp_tracy::Zone::off()
            };
            // Timed only where it is counted (the CPU's copies, fills and
            // steps of ours): most steps are refreshes and shader-write
            // declarations, 14,000 a frame, and a clock read each was part
            // of a run's 2.3% of the submitting thread in the clock.
            let started = matches!(step, Step::Copy(..) | Step::Fill(..) | Step::Run(_) | Step::Host(_) | Step::HostRead(..))
                .then(std::time::Instant::now);
            let since = || started.map_or(0, |s| s.elapsed().as_micros() as u64);
            let copied = match step {
                &Step::Copy(dst, src, len, made) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = made;
                    // On the card, behind the flights ([`copy_late`]).
                    if let Some((source, dest, extra)) = PLANNED.with(|p| match p.borrow().get(&(step as *const Step as usize)) {
                        Some(Planned::Copy(a, b, _, _, extra)) => Some((a.clone(), b.clone(), extra.clone())),
                        _ => None,
                    }) {
                        self.copy_on_card(&source, &dest, dst, src, len, batch);
                        CARD_ORDER[0].fetch_add(1, Ordering::Relaxed);
                        CARD_ORDER[1].fetch_add(len as u64, Ordering::Relaxed);
                        // Other copies over the destination's bytes that the
                        // submission refreshes after the copy: the same.
                        for (other, a, b) in &extra {
                            self.copy_on_card(&source, other, *a, src + (a - dst), b - a, batch);
                            CARD_ORDER[8].fetch_add(1, Ordering::Relaxed);
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::safecopy::count_step(made, crate::safecopy::how::CARD, len);
                        continue;
                    }
                    batch.title_written();
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    let read = crate::safecopy::step();
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    #[cfg(feature = "diagnostics")]
                    crate::safecopy::count_step(made, read.how(), len);
                    drop(read);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    len
                }
                &Step::Fill(dst, src, len, made) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = made;
                    // On the card, in the list's prelude ([`fill_late`]).
                    if let Some((shadow, chunk, at, from)) = PLANNED.with(|p| match p.borrow().get(&(step as *const Step as usize)) {
                        Some(Planned::Fill(shadow, chunk, at, from, ..)) => Some((shadow.clone(), chunk.clone(), *at, *from)),
                        _ => None,
                    }) {
                        // The title's bytes there first (the refresh leaves
                        // what the shaders are writing alone); they go up
                        // ahead of the lists.
                        batch.add(&shadow, src, len, Ask::sized(Who::Fill, len as u64));
                        self.mark_dirty(DIRTY_CARD_FILLS);
                        self.card_fills.lock().unwrap_or_else(|e| e.into_inner()).push((chunk, at, shadow, from, len as u64));
                        FILL_LATE[0].fetch_add(1, Ordering::Relaxed);
                        FILL_LATE[4].fetch_add(len as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        crate::safecopy::count_step(made, crate::safecopy::how::CARD, len);
                        continue;
                    }
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    // Its source in place where views the runtime mapped
                    // show it (`crate::safecopy::read`).
                    let read = crate::safecopy::step();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    #[cfg(feature = "diagnostics")]
                    crate::safecopy::count_step(made, read.how(), len);
                    drop(read);
                    len
                }
                Step::Refresh(shadow, address, len, ask) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    // What other copies' shaders write there, from them on
                    // the card behind the flights ([`refresh_late`]): those
                    // bytes closed to this copy's refreshes first (the
                    // refresh leaves them as they are), until this flight
                    // lands.
                    PLANNED.with(|p| {
                        if let Some(Planned::Refresh(pieces)) = p.borrow().get(&(step as *const Step as usize)) {
                            for (source, a, b) in pieces {
                                if let (Some(from), Some(to)) = (source.offset_in(*a as u64), shadow.offset_in(*a as u64)) {
                                    {
                                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
                                        shadow.closing(*a, b - a);
                                    }
                                    self.mark_dirty(DIRTY_CARD_CLOSED);
                                    self.card_closed.lock().unwrap_or_else(|e| e.into_inner()).push((
                                        shadow.clone(),
                                        *a,
                                        b - a,
                                        source.clone(),
                                    ));
                                    batch.card_copies.push(CardCopy {
                                        src: source.clone(),
                                        from,
                                        dst: shadow.clone(),
                                        to,
                                        len: (b - a) as u64,
                                    });
                                    CARD_ORDER[4].fetch_add((b - a) as u64, Ordering::Relaxed);
                                }
                            }
                            CARD_ORDER[3].fetch_add(1, Ordering::Relaxed);
                            if !shadow.carded() {
                                CARD_ORDER[9].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    });
                    batch.add(shadow, *address, *len, *ask);
                    continue;
                }
                Step::Exact(shadow, address, len, ask) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    batch.add_exact(shadow, *address, *len, *ask);
                    continue;
                }
                Step::Run(work) | Step::Host(work) | Step::HostRead(_, _, work) => {
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                    }
                    let phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    work();
                    drop(phase);
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, since());
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    if batch.has(shadow) {
                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RefreshOne);
                        batch.flush_one(shadow);
                    }
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
            };
            PREPARING[0].fetch_add(since(), Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
    }
}

/// A submission's refreshes of host copies run on several threads, a copy
/// to a thread, when a flush holds four or more.
///
/// A submission brings some sixty copies up to date: for each, the pages
/// the title wrote are asked for and read through the kernel into the
/// copy. One after the other on the submitting thread that was the frame
/// line's "copies", 45-50 ms a frame, and the copies have nothing to do
/// with one another: each refresh writes its own copy and its own notes,
/// and reads title memory. So the copies of a flush are spread over the
/// threads kept for the snapshots (`crate::shadow::wide`). The write-watch
/// journal and the guards are behind their own locks, as they are for the
/// title's threads.
const WIDE_FROM: usize = 4;

/// Since the last frame-rate line: flushes spread
/// over threads, their wall time (us), their jobs (a copy each), the jobs'
/// summed time, the longest job of each flush summed, and the time the
/// submitting thread spent in jobs itself.
#[cfg(feature = "diagnostics")]
static WIDE_REFRESH: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    /// Owned by this submission until moved to [`Host::card_before`].
    /// An unwind drops these with the batch before its storage can be reused.
    card_copies: Vec<CardCopy>,
    refreshes: Vec<Gathered>,
    // Reused only after the preceding parallel refresh has joined.
    wide_bytes: Option<std::sync::Arc<AtomicU64>>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: FastMap<usize, usize>,
}

/// What a batch has gathered for one copy.
struct Gathered {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// The span that covers its plain refreshes (`Step::Refresh`; `from >
    /// to`: none).
    from: usize,
    to: usize,
    /// The ranges to bring up to date exactly (`Step::Exact`).
    exact: Vec<(usize, usize)>,
    /// With `LARP_ASK_WHY=1`: the plain refreshes (address, bytes, who
    /// asked) and the exact ones (`crate::askwhy`), in order.
    #[cfg(feature = "diagnostics")]
    members: Vec<(usize, usize, Ask)>,
    #[cfg(feature = "diagnostics")]
    exact_members: Vec<(usize, usize, Ask)>,
}

impl Batch {
    /// The copy's entry, made if it has none.
    fn entry(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> &mut Gathered {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let at = match self.index.get(&key) {
            Some(&at) => at,
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push(Gathered {
                    shadow: shadow.clone(),
                    from: usize::MAX,
                    to: 0,
                    exact: Vec::new(),
                    #[cfg(feature = "diagnostics")]
                    members: Vec::new(),
                    #[cfg(feature = "diagnostics")]
                    exact_members: Vec::new(),
                });
                self.refreshes.len() - 1
            }
        };
        &mut self.refreshes[at]
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize, ask: Ask) {
        let end = address + len;
        let r = self.entry(shadow);
        (r.from, r.to) = (r.from.min(address), r.to.max(end));
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            r.members.push((address, len, ask));
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = ask;
    }

    /// A range of `shadow`'s copy to bring up to date exactly
    /// (`Step::Exact`).
    fn add_exact(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize, ask: Ask) {
        let r = self.entry(shadow);
        r.exact.push((address, address + len));
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            r.exact_members.push((address, len, ask));
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = ask;
    }

    /// Whether a refresh of `shadow`'s copy is gathered.
    fn has(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        self.index.contains_key(&(std::sync::Arc::as_ptr(shadow) as usize))
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let Some(at) = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        let gathered = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.shadow) as usize, at);
        }
        Self::update::<false>(gathered, &PREPARING[1]);
    }

    /// Brings what was gathered for a copy up to date, timed.
    fn update<const PARALLEL: bool>(gathered: Gathered, bytes: &AtomicU64) {
        // Parallel batches publish elapsed time once at the join. A present
        // may sample or drain the counters while the workers are running.
        let timer = || (cfg!(feature = "diagnostics") || !PARALLEL).then(std::time::Instant::now);
        let record = |started: Option<std::time::Instant>, copied: usize| {
            let us = started.map_or(0, |at| at.elapsed().as_micros() as u64);
            if !PARALLEL {
                PREPARING[0].fetch_add(us, Ordering::Relaxed);
            }
            bytes.fetch_add(copied as u64, Ordering::Relaxed);
            us
        };
        let Gathered { shadow, from, to, .. } = &gathered;
        // (Plain refreshes there were: `from` is their lowest address.)
        if from <= to {
            // Why it asks (`crate::askwhy`).
            #[cfg(feature = "diagnostics")]
            let why = !gathered.members.is_empty();
            #[cfg(feature = "diagnostics")]
            if why {
                crate::askwhy::begin();
            }
            let started = timer();
            let copied = shadow.update(*from, to - from);
            let _us = record(started, copied);
            #[cfg(feature = "diagnostics")]
            if why {
                crate::askwhy::end(shadow, *from, *to, &gathered.members, crate::askwhy::Unit::Update);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::range(*from, to - from, _us, 0);
        }
        if !gathered.exact.is_empty() {
            let started = timer();
            let (ranges, copied, busy) = shadow.take_exact(&gathered.exact);
            let _us = record(started, copied);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::taken_exact(ranges, copied as u64, busy as u64, _us);
            #[cfg(not(feature = "diagnostics"))]
            let _ = (ranges, busy);
            #[cfg(feature = "diagnostics")]
            if !gathered.exact_members.is_empty() {
                let low = gathered.exact.iter().map(|r| r.0).min().unwrap_or(0);
                let high = gathered.exact.iter().map(|r| r.1).max().unwrap_or(0);
                crate::askwhy::end(shadow, low, high, &gathered.exact_members, crate::askwhy::Unit::Exact);
            }
        }
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first.
    fn title_written(&mut self) {
        self.flush();
    }

    fn flush(&mut self) {
        let _zone = larp_tracy::zone!("flush: refreshes");
        self.index.reuse();
        let _phase = crate::vmcalls::enter(if self.refreshes.len() >= WIDE_FROM {
            crate::vmcalls::Phase::RefreshWide
        } else {
            crate::vmcalls::Phase::RefreshSmall
        });
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1 && !crate::watch::kept();
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.from <= r.to && !r.shadow.unwatched())
                .map(|r| (r.from, r.to))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if self.refreshes.len() >= WIDE_FROM {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // Publish time and bytes together at the join. A present during
            // the batch must not attribute worker bytes to an earlier frame.
            let bytes = self.wide_bytes.get_or_insert_with(Default::default);
            let worker_bytes = bytes.clone();
            let copy = move |gathered| Self::update::<true>(gathered, &worker_bytes);
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            {
                // Diagnostics ([`WIDE_REFRESH`]): each job's time, the longest,
                // and the submitting thread's own share.
                let me = std::thread::current().id();
                let times = std::sync::Arc::new([const { std::sync::atomic::AtomicU64::new(0) }; 3]);
                let n = self.refreshes.len() as u64;
                let items: Vec<_> = self.refreshes.drain(..).collect();
                let times_work = times.clone();
                crate::shadow::wide_for_each(items, move |gathered| {
                    let at = std::time::Instant::now();
                    copy(gathered);
                    let us = at.elapsed().as_micros() as u64;
                    times_work[0].fetch_add(us, Ordering::Relaxed);
                    times_work[1].fetch_max(us, Ordering::Relaxed);
                    if std::thread::current().id() == me {
                        times_work[2].fetch_add(us, Ordering::Relaxed);
                    }
                });
                let wall = started.elapsed().as_micros() as u64;
                for (i, v) in [1, wall, n, times[0].load(Ordering::Relaxed), times[1].load(Ordering::Relaxed), times[2].load(Ordering::Relaxed)]
                    .into_iter()
                    .enumerate()
                {
                    WIDE_REFRESH[i].fetch_add(v, Ordering::Relaxed);
                }
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                let items: Vec<_> = self.refreshes.drain(..).collect();
                crate::shadow::wide_for_each(items, copy);
            }
            let copied = bytes.swap(0, Ordering::Relaxed);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            PREPARING[1].fetch_add(copied, Ordering::Relaxed);
        } else {
            for gathered in self.refreshes.drain(..) {
                Self::update::<false>(gathered, &PREPARING[1]);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
#[track_caller]
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    let _zone = larp_tracy::zone_fine!("copy of title memory");
    // A title copy to or from a piece's address (`crate::pieces`) is made
    // on the card (`crate::list` `copy_owned`); here it is refused.
    if title_dst && (crate::pieces::holds(dst as u64, len as u64) || crate::pieces::holds(src as u64, len as u64)) {
        crate::pieces::refused(crate::pieces::Refused::TitleCopy, dst as u64, len as u64);
        return;
    }
    // Into a live piece's system copy: the piece does not see it (counted).
    #[cfg(feature = "diagnostics")]
    if title_dst {
        crate::pieces::ours(dst as usize, len, crate::pieces::Ours::TitleCopy);
    }
    // A source in a buffer the GPU owns (`crate::wcheap`): its bytes there
    // are not the GPU's; counted by reader.
    if crate::regions::touches_taken(src as usize, len) {
        crate::regions::stale_read(src as usize, len, std::panic::Location::caller());
    }
    if len == 0 {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(src as usize, len);
    #[cfg(feature = "diagnostics")]
    if title_dst {
        crate::regions::into(dst as usize, len);
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (one run: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // The kernel writes the destination: it must not be guarded. Its
    // consumers are told when this is dropped, at the function's end,
    // whichever way below the bytes went in.
    let _written = title_dst.then(|| {
        // A title copy carried out in title memory: buffer objects of
        // `crate::bufobj`'s class there leave it.
        crate::bufobj::layer_writes(dst as usize, len);
        crate::watch::writing(dst as usize, len)
    });
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    // Into title memory: through the kernel (its protection is the
    // title's, or ours just given back; `crate::safecopy` reads in place
    // only into memory of ours).
    let whole = read_to(src, dst, len, !title_dst);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len, !title_dst);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    let _zone = larp_tracy::zone!("read around unmapped pages");
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining, true);
            break;
        }
        // Diagnostics: a guard page in a copy's range (a thread's stack
        // beside title memory), said once per region.
        #[cfg(feature = "diagnostics")]
        if info.State == MEM_COMMIT && info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD != 0 {
            static SAID: Mutex<Vec<usize>> = Mutex::new(Vec::new());
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            if said.len() < 64 && !said.contains(&(info.AllocationBase as usize)) {
                said.push(info.AllocationBase as usize);
                tracing::debug!(
                    copy = format_args!("{:#x}+{:#x}", src as usize, len),
                    region = format_args!("{:#x}+{:#x}", info.BaseAddress as usize, info.RegionSize),
                    allocation = format_args!("{:#x}", info.AllocationBase as usize),
                    "title memory copies: a copy spans a guard page, read as zeros (said once per region, the first 64)"
                );
            }
        }
        // A guard page (a thread's stack beside title memory)
        // holds nothing of the title's GPU data: zeros, without touching it
        // (reading it takes the guard off, or overflows a stack). Two runs
        // found copies of title memory reaching ten guard pages at
        // the bottom of thread stacks (a window at 0, windows in the low
        // heaps), each read through the kernel.
        let guard = info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD != 0;
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS || guard {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n, true);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize, in_place: bool) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read_to(at as *const u8, to, n, in_place) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read_to(at as *const u8, to, n, in_place) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    // SAFETY: inside the destination, which is mapped.
                    unsafe { to.write_bytes(0, n) };
                }
            });
        }
    });
}

/// The flights in `line`, oldest first.
fn flights_of(line: &Line) -> Vec<&Flight> {
    line.line
        .iter()
        .filter_map(|l| match l {
            Late::Run(flight) => Some(flight),
            _ => None,
        })
        .collect()
}

/// Says `flights` (oldest first, the order they land in; each host queue
/// runs its own in that order): their numbers, then each one's lists in
/// the order they run, each with its
/// pipelines (the title's programs it binds, and of the layer's own passes
/// the host ray-tracing builds and position copies) and, for the
/// first `noted` flights in a diagnostics build, the commands it noted
/// (`LARP_D3D12_DRED`). `what` heads every line; `error` says them as
/// errors, else as warnings.
fn say_flights(flights: &[&Flight], what: &str, noted: usize, error: bool) {
    macro_rules! say {
        ($($t:tt)*) => {
            if error { tracing::error!($($t)*) } else { tracing::warn!($($t)*) }
        };
    }
    let numbers: Vec<u64> = flights.iter().map(|f| f.number).collect();
    say!("{what}: {} flights, oldest first (the order they land in): submissions {numbers:?}", flights.len());
    for (i, f) in flights.iter().enumerate() {
        #[cfg(not(feature = "diagnostics"))]
        let _ = (i, noted);
        for (k, &n) in f.order.iter().enumerate() {
            let Some(list) = f.lists.get(n).map(crate::list::Detached::host) else { continue };
            let pipelines = list.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone();
            #[cfg(feature = "diagnostics")]
            let notes = list.notes.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            let count = format!("{} commands noted, ", notes.len());
            #[cfg(not(feature = "diagnostics"))]
            let count = "";
            say!(
                "{what}, submission {} ({} queue, fence {}), list {n} ({} of {} as they run): {count}pipelines {pipelines:?}",
                f.number,
                crate::queues::name(f.queue),
                f.fence,
                k + 1,
                f.order.len()
            );
            #[cfg(feature = "diagnostics")]
            if i < noted {
                for note in notes.iter().take(400) {
                    say!("{what}, submission {}, list {n} command: {}", f.number, note.0.chars().take(6000).collect::<String>());
                }
            }
        }
    }
}

/// Diagnostics: the flights the card has not finished, as the line holds
/// them now, each with its lists' pipelines and host queue, and the first
/// one's noted commands (each host queue runs its flights in order, so the
/// card stands in that one or in the first of the other queue's). Said
/// when a wait for the card does not end ([`wait_card`]).
#[cfg(feature = "diagnostics")]
fn unfinished_flights() {
    let Ok(line) = LINE.try_lock() else {
        tracing::warn!("unfinished: the line of flights is locked");
        return;
    };
    let flights = flights_of(&line);
    if flights.is_empty() {
        tracing::warn!("unfinished: no flight in the line");
        return;
    }
    say_flights(&flights, "unfinished", 1, false);
}

/// Diagnostics: the rest of a wait for the card that already took long, in
/// 1 s slices; a removed host device ends the run here. With vkd3d-proton's
/// fault report or breadcrumbs on (`VKD3D_CONFIG=fault`, `breadcrumbs`) a
/// removed device's fences stay where they were (its `command.c`,
/// `d3d12_device_removed_unblocks_fences`), so the wait would never end.
#[cfg(feature = "diagnostics")]
fn wait_long(event: HANDLE, what: &str) {
    loop {
        // SAFETY: an event of ours.
        if unsafe { WaitForSingleObject(event, 1000) } != windows::Win32::Foundation::WAIT_TIMEOUT {
            return;
        }
        // SAFETY: a plain query.
        if let Some(host) = host()
            && unsafe { host.device.GetDeviceRemovedReason() }.is_err()
        {
            fail(format_args!("host GPU device removed while {what} waited for the card"));
        }
    }
}

/// Waits for `event`, which the card sets at a fence value. With the
/// debugging aids, a wait of more than 10 s is said (once per wait, and
/// again when it ends): a title that stops making frames with no other
/// line then shows whether the card is what it waits for (a shader that
/// does not end, a fence nothing signals) or not; a removed device found
/// after that ends the run ([`wait_long`]).
fn wait_card(event: HANDLE, what: &'static str) {
    let _noted = crate::stall::doing(crate::stall::Doing::CardWait, 0);
    if cardwait::mode() != cardwait::Mode::Off {
        cardwait::wait(event, what, || {
            #[cfg(feature = "diagnostics")]
            unfinished_flights();
        });
        return;
    }
    #[cfg(feature = "diagnostics")]
    {
        let started = std::time::Instant::now();
        // SAFETY: an event of ours.
        if unsafe { WaitForSingleObject(event, 10_000) } != windows::Win32::Foundation::WAIT_TIMEOUT {
            return;
        }
        tracing::warn!(what, "card wait: not ended after 10 s");
        unfinished_flights();
        wait_long(event, what);
        tracing::warn!(what, ms = started.elapsed().as_millis() as u64, "card wait: ended after all");
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = what;
        // SAFETY: an event of ours.
        unsafe { WaitForSingleObject(event, INFINITE) };
    }
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
#[track_caller]
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    // In a buffer the GPU owns (`crate::wcheap`): counted by reader.
    if crate::regions::touches_taken(src as usize, dst.len()) {
        crate::regions::stale_read(src as usize, dst.len(), std::panic::Location::caller());
    }
    read_title(src, dst)
}

/// [`read_into`] with no count of reads inside buffers the GPU owns: for
/// the one reader that is meant to read them, the upload of a taken
/// buffer's bytes to its copy on the card (`crate::shadow`).
pub(crate) fn read_title(src: *const u8, dst: &mut [u8]) -> bool {
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(src as usize, dst.len());
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_to(src, dst, len, true)
}

/// [`read`]; in place ([`crate::safecopy`]) only with `in_place` (the
/// destination is memory of ours) and where the source is known readable.
fn read_to(src: *const u8, dst: *mut u8, len: usize, in_place: bool) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // In place, with no call into the system (`crate::safecopy`), where
    // the source is known readable; else the kernel, as before.
    if in_place && crate::safecopy::read(src, dst, len) {
        return true;
    }
    if !in_place {
        // When both source and destination lie inside committed RW title heaps
        // (zero guard pages), copy in-place via AVX2/VEH instead of ReadProcessMemory.
        if crate::regions::in_committed_heap(src as usize, len)
            && crate::regions::in_committed_heap(dst as usize, len)
            && crate::safecopy::copy_known(src, dst, len)
        {
            crate::safecopy::step_read(crate::safecopy::how::HEAPS);
            return true;
        }
        crate::safecopy::not_in_place(0, len);
        crate::safecopy::step_read(crate::safecopy::how::TITLE_DST);
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    // (timed with `crate::vmcalls` in diagnostics builds)
    crate::vmcalls::timed(
        || unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) },
        |_| crate::vmcalls::Vm::Read,
    ) != 0
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether we run under Wine (ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: OnceLock<bool> = OnceLock::new();
    *WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone. Whether every byte was
/// written: if not, a 4 KiB piece or more was not (others may have been).
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // Under Wine, writes into our own process (`NtWriteVirtualMemory`,
    // `WriteProcessMemory`) are wineserver requests, thousands a second
    // in gameplay behind one busy server thread; a read of our own process
    // is copied in place, and checks that its destination is writable
    // first. So there the write is a read from the host copy into the
    // title page.
    let wine = on_wine();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        let mut done = 0;
        if wine {
            // SAFETY: the source is our mapped host copy; Wine checks the
            // destination before it copies.
            return unsafe {
                ReadProcessMemory(GetCurrentProcess(), from.cast(), at as _, n, &mut done) != 0
            };
        }
        // Elsewhere with the kernel's own call (`NtWriteVirtualMemory`) and
        // not `WriteProcessMemory`, which first asks what the pages are (as
        // `VirtualQuery` does: about 2 ms a call in the title's big pools,
        // see [`copy_mapped`]): putting back what shaders wrote cost
        // 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their
        // size.
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination and writes nothing it cannot (the caller opened its
        // guards: `crate::watch::writing`).
        unsafe { NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0 }
    };
    // (timed with `crate::vmcalls` in diagnostics builds)
    let write = |at: usize, n: usize| crate::vmcalls::timed(|| write(at, n), |_| crate::vmcalls::Vm::Write);
    if len == 0 || write(dst as usize, len) {
        return true;
    }
    let mut all = true;
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if !write(at, n) {
                    all = false;
                    crate::shadow::race(7, || format!("our write into title memory at {at:#x}+{n:#x} failed"));
                }
            });
        }
    });
    all
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn read_back_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        // A piece of a heap of ours (`crate::heaps`): a copy fills what is
        // read from it.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::ReadBack,
            pool,
            size,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            note_buffer("read-back", &buffer, size);
            return Some(buffer);
        }
        crate::made::at("read-back buffer", size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::hostmem::committed(pool, &heap, b);
                note_buffer("read-back", b, size);
            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no read-back buffer");
                None
            }
        }
    }

    /// A buffer in the upload heap, mapped for writing, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn upload_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        // A piece of a heap of ours (`crate::heaps`): the CPU fills what it
        // sends, so what the piece held before does not matter.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Upload,
            pool,
            size,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live upload buffer, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                note_buffer("upload", &buffer, size);
                return Some((buffer, data.cast()));
            }
        }
        crate::made::at("upload buffer", size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &heap, b);
                    note_buffer("upload", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no upload buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;

fn buffers() -> u32 {
    if !crate::xefg::on() && crate::streamline::active() {
        crate::streamline::buffers()
    } else {
        BUFFERS
    }
}

/// Whether the swap chain was made to present without waiting for the
/// screen's refresh and with tearing allowed (the system says it can:
/// `DXGI_FEATURE_PRESENT_ALLOW_TEARING`). A present that names it goes to the
/// screen when it is made, which a screen of variable refresh follows
/// (G-SYNC, FreeSync); one that does not is held to the fixed refresh, in a
/// window as on the whole screen. Set where the swap chain is made.
static TEARING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The swap chain's flags, at its making and at every resize (which must
/// name them again).
fn swap_chain_flags() -> DXGI_SWAP_CHAIN_FLAG {
    if TEARING.load(Ordering::Relaxed) { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING } else { DXGI_SWAP_CHAIN_FLAG(0) }
}

/// The flags of a present at interval 0 ([`TEARING`]).
pub(crate) fn present_flags() -> DXGI_PRESENT {
    if TEARING.load(Ordering::Relaxed) { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) }
}

/// Whether explicit VSync (`LARP_VSYNC=1`) was requested.
pub(crate) fn vsync_requested() -> bool {
    static VSYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VSYNC.get_or_init(|| {
        std::env::var("LARP_VSYNC")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    })
}

/// Resolved `(sync_interval, flags)` for `IDXGISwapChain::Present`.
/// When `LARP_VSYNC=1`, uses `Present(1, 0)` on plain/FSR/XeSS paths and on
/// Streamline DLSS-G when `is_vsync_support_available` is supported (falling
/// back to `Present(0, 0)` if Streamline explicitly reports VSync unsupported).
pub(crate) fn present_params() -> (u32, DXGI_PRESENT) {
    if vsync_requested() {
        if crate::streamline::active()
            && crate::dlssfg::dlss_wanted()
            && crate::streamline::dlssg_vsync_supported() == Some(false)
        {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "VSync: Streamline reports DLSS-G VSync unavailable on this driver/display \
                     (is_vsync_support_available=false); falling back to sync_interval=0 without tearing"
                );
            }
            return (0, DXGI_PRESENT(0));
        }
        return (1, DXGI_PRESENT(0));
    }
    (0, present_flags())
}

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: HWND,
    meter: Meter,
}

/// The profiler's plots (`larp_tracy`), at each present: the frame's
/// time and its share of counters, some of which the lines below take
/// every second (`Second`) or every five (`Lines`, diagnostics builds).
/// Each is read at every present and the difference plotted; a counter
/// taken by a line counts from 0 again.
struct Plots {
    at: Option<std::time::Instant>,
    last: [u64; PLOTTED],
}

/// [`Plots::read`]'s figures, and those of them the one-second lines take.
const PLOTTED: usize = 17;
const TAKEN_EACH_SECOND: [usize; 7] = [2, 4, 5, 6, 7, 8, 9];
#[cfg(feature = "diagnostics")]
const TAKEN_BY_LINES: [usize; 7] = [10, 11, 12, 13, 14, 15, 16];

impl Plots {
    fn new() -> Plots {
        Plots { at: None, last: Plots::read() }
    }

    fn read() -> [u64; PLOTTED] {
        let mut v = [0; PLOTTED];
        if !larp_tracy::ON {
            return v;
        }
        v[0] = crate::draw::drawn();
        v[1] = crate::draw::dispatched();
        v[2] = crate::draw::dropped_now();
        v[3] = STARTED.load(Ordering::Relaxed);
        v[4] = SUBMISSION_US[0].load(Ordering::Relaxed);
        v[5] = SUBMISSION_US[1].load(Ordering::Relaxed);
        for i in 0..2 {
            v[6 + i] = PREPARING[i].load(Ordering::Relaxed);
        }
        v[8] = COPY_BACK[0].load(Ordering::Relaxed);
        v[9] = COPY_BACK[1].load(Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, count};
            for (i, c) in [C::Copies, C::CopyBytes, C::Refreshes, C::RefreshBytes, C::RecordCalls, C::RecordNs, C::WatchUs]
                .into_iter()
                .enumerate()
            {
                v[10 + i] = count(c);
            }
        }
        v
    }

    /// A frame was presented: its plots.
    fn frame(&mut self) {
        if !larp_tracy::ON {
            return;
        }
        let now = Plots::read();
        let d: [f64; PLOTTED] = std::array::from_fn(|i| now[i].saturating_sub(self.last[i]) as f64);
        self.last = now;
        let at = std::time::Instant::now();
        if let Some(before) = self.at.replace(at) {
            larp_tracy::plot!("frame ms", (at - before).as_secs_f64() * 1e3);
        }
        larp_tracy::plot!("draws", d[0]);
        larp_tracy::plot!("dispatches", d[1]);
        larp_tracy::plot!("draws dropped", d[2]);
        larp_tracy::plot!("pipelines being made", crate::pipeline::making() as f64);
        larp_tracy::plot!("submissions", d[3]);
        larp_tracy::plot!("submissions: preparing ms", d[4] / 1e3);
        larp_tracy::plot!("submissions: waiting for the card ms", d[5] / 1e3);
        larp_tracy::plot!("copies ms", d[6] / 1e3);
        larp_tracy::plot!("copies MB", d[7] / 1e6);
        larp_tracy::plot!("copying back ms", d[8] / 1e3);
        larp_tracy::plot!("copying back MB", d[9] / 1e6);
        #[cfg(feature = "diagnostics")]
        {
            larp_tracy::plot!("title copies", d[10]);
            larp_tracy::plot!("title copies MB", d[11] / 1e6);
            larp_tracy::plot!("refreshes", d[12]);
            larp_tracy::plot!("refreshes MB", d[13] / 1e6);
            larp_tracy::plot!("list calls", d[14]);
            larp_tracy::plot!("list calls ms", d[15] / 1e6);
            larp_tracy::plot!("write-watch askings ms", d[16] / 1e3);
        }
    }

    /// The counters `which` were taken (set to 0) by a line.
    fn taken(&mut self, which: &[usize]) {
        for &i in which {
            self.last[i] = 0;
        }
    }
}

/// A copy counter pair (microseconds and bytes). The once-a-second line
/// drains these counters *after* a present. Work between that sample and
/// the drain belongs to the next interval.
#[derive(Default)]
struct HitchCopies {
    last: [u64; 2],
    carry: [u64; 2],
}

impl HitchCopies {
    fn sample(&mut self, now: [u64; 2]) -> [u64; 2] {
        let last = std::mem::replace(&mut self.last, now);
        let carry = std::mem::take(&mut self.carry);
        // Treat an unexpected counter reset as zero activity.
        std::array::from_fn(|i| carry[i] + now[i].saturating_sub(last[i]))
    }

    fn drained(&mut self, total: [u64; 2]) {
        self.carry = self.sample(total);
        self.last = [0; 2];
    }
}

#[test]
fn hitch_copy_samples_separate_consecutive_frames() {
    let mut prep = HitchCopies::default();
    let mut back = HitchCopies::default();
    // The first present establishes the baseline, including any startup work.
    prep.sample([300, 500]);
    back.sample([50, 20]);
    assert_eq!(prep.sample([450, 900]), [150, 400]);
    assert_eq!(back.sample([50, 20]), [0, 0]);
    assert_eq!(prep.sample([450, 900]), [0, 0]);
    assert_eq!(back.sample([90, 70]), [40, 50]);
}

#[test]
fn hitch_copy_samples_straddle_the_second_counter_reset() {
    let mut copies = HitchCopies::default();
    assert_eq!(copies.sample([400, 100]), [400, 100]);
    assert_eq!(copies.sample([550, 1000]), [150, 900]);
    copies.drained([600, 1020]);
    assert_eq!(copies.sample([250, 880]), [300, 900]);
    assert_eq!(copies.sample([250, 880]), [0, 0]);
    // A correction to elapsed time must not wrap or hide a byte delta.
    assert_eq!(copies.sample([200, 920]), [0, 40]);
    copies.drained([200, 920]);
    assert_eq!(copies.sample([5, 6]), [5, 6]);
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
struct Meter {
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// When the frame before was presented, and the times between
    /// presents since the last logged line, in microseconds
    /// ([`Meter::intervals_line`]).
    presented: Option<std::time::Instant>,
    intervals: Vec<u32>,
    prep_copies: HitchCopies,
    back_copies: HitchCopies,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
    plots: Plots,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            presented: None,
            intervals: Vec::new(),
            prep_copies: HitchCopies::default(),
            back_copies: HitchCopies::default(),
            caption: None,
            plots: Plots::new(),
        }
    }

    /// The line of the times between the title's presents since the last
    /// such line, each taken where the present call returned: how even
    /// the frames reach the screen, which the frame line's average does
    /// not say. The title moves its world by the time its frame before took,
    /// so what shows as uneven motion is the change from
    /// one time to the next.
    fn intervals_line(&mut self) {
        let mut times = std::mem::take(&mut self.intervals);
        if times.len() >= 2 {
            let mut steps: Vec<u32> = times.windows(2).map(|w| w[0].abs_diff(w[1])).collect();
            times.sort_unstable();
            steps.sort_unstable();
            let at = |sorted: &[u32], share: f64| {
                f64::from(sorted[((sorted.len() - 1) as f64 * share).round() as usize]) / 1e3
            };
            tracing::info!(
                "times between presents over {} frames: shortest {:.1} ms, median {:.1}, 95th percentile {:.1}, 99th \
                 {:.1}, longest {:.1}; change from one to the next: median {:.1} ms, 95th percentile {:.1}, largest {:.1}; \
                 total interval {} us",
                times.len(),
                at(&times, 0.0),
                at(&times, 0.5),
                at(&times, 0.95),
                at(&times, 0.99),
                at(&times, 1.0),
                at(&steps, 0.5),
                at(&steps, 0.95),
                at(&steps, 1.0),
                times.iter().map(|&us| u64::from(us)).sum::<u64>(),
            );
        }
        times.clear();
        self.intervals = times;
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        let now = std::time::Instant::now();
        let h_us = HITCH_US.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
        #[cfg(feature = "diagnostics")]
        let fence_waits = crate::fence::waits::drain();
        let drawn_now = crate::draw::drawn();
        let frame_draws = drawn_now.saturating_sub(HITCH_DRAWN_PREV.swap(drawn_now, Ordering::Relaxed));
        let thresh = hitch_threshold_us();
        let [copies, back] = if thresh != 0 {
            [
                self.prep_copies.sample(PREPARING.each_ref().map(|v| v.load(Ordering::Relaxed))),
                self.back_copies.sample(COPY_BACK.each_ref().map(|v| v.load(Ordering::Relaxed))),
            ]
        } else {
            [[0; 2]; 2]
        };
        if let Some(before) = self.presented.replace(now) {
            let dt_us = (now - before).as_micros().min(u128::from(u32::MAX)) as u32;
            self.intervals.push(dt_us);
            if thresh > 0 && u64::from(dt_us) >= thresh && !crate::pipeline::startup_active() {
                // Samples overlap across workers and nested waits. They
                // cannot be summed or subtracted from wall-clock time.
                tracing::warn!(
                    dt_ms = format_args!("{:.1}", f64::from(dt_us) / 1e3),
                    present_ms = format_args!("{:.1}", h_us[HITCH_PRESENT] as f64 / 1e3),
                    dlssfg_ms = format_args!("{:.1}", h_us[HITCH_DLSSFG] as f64 / 1e3),
                    prep_ms = format_args!("{:.1}", h_us[HITCH_PREP] as f64 / 1e3),
                    pre_prep_ms = format_args!("{:.1}", h_us[HITCH_PRE_PREP] as f64 / 1e3),
                    gpu_wait_ms = format_args!("{:.1}", h_us[HITCH_GPU_WAIT] as f64 / 1e3),
                    thin_wait_ms = format_args!("{:.1}", h_us[HITCH_THIN_WAIT] as f64 / 1e3),
                    reflex_ms = format_args!("{:.1}", h_us[HITCH_REFLEX] as f64 / 1e3),
                    frame_wait_ms = format_args!("{:.1}", h_us[HITCH_FRAME_WAIT] as f64 / 1e3),
                    heapfeed_ms = format_args!("{:.1}", h_us[HITCH_HEAPFEED] as f64 / 1e3),
                    pso_wait_ms = format_args!("{:.1}", h_us[HITCH_PSO_WAIT] as f64 / 1e3),
                    copies_ms = format_args!("{:.1}", copies[0] as f64 / 1e3),
                    copies_mb = format_args!("{:.2}", copies[1] as f64 / 1e6),
                    copyback_ms = format_args!("{:.1}", back[0] as f64 / 1e3),
                    copyback_mb = format_args!("{:.2}", back[1] as f64 / 1e6),
                    draws = frame_draws,
                    making = crate::pipeline::making(),
                    "hitch: frame interval exceeded threshold"
                );
                #[cfg(feature = "diagnostics")]
                if let Some([(title_count, title_us), (null_count, null_us)]) = fence_waits {
                    tracing::warn!(
                        dt_us,
                        title_wait_on_address_count = title_count,
                        title_wait_on_address_us = title_us,
                        null_event_condvar_count = null_count,
                        null_event_condvar_us = null_us,
                        "fence waits: cumulative CPU elapsed for waits completed since last present across all threads \
                         (may overlap, neither GPU time nor frame attribution)"
                    );
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        tracing::trace!(target: "larp_gpu::frame", token = crate::frame::current(), "present: counted");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        self.plots.frame();
        crate::list::thin_frame(now);
        crate::overlay::perf::frame();
        crate::cardzones::frame();
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let prep = PREPARING.each_ref().map(|v| v.swap(0, Ordering::Relaxed));
        let back = COPY_BACK.each_ref().map(|v| v.swap(0, Ordering::Relaxed));
        if thresh != 0 {
            self.prep_copies.drained(prep);
            self.back_copies.drained(back);
        }
        let [copy_ms, copy_mb] = [0, 1].map(|i| prep[i] as f64 / [1e3, 1e6][i] / frames);
        let [back_ms, back_mb] = [0, 1].map(|i| back[i] as f64 / [1e3, 1e6][i] / frames);
        let dropped_count = crate::draw::take_dropped();
        let dropped = dropped_count as f64 / frames;
        self.plots.taken(&TAKEN_EACH_SECOND);
        let indirect_count = crate::list::take_indirect();
        let indirect = indirect_count as f64 / frames;
        // A single lost draw can round to zero in the per-frame summary.
        // Reuse the same interval and counters without draining them twice.
        #[cfg(feature = "replay")]
        if crate::capture::folder().is_some() {
            tracing::info!(
                target: "larp_gpu::visual",
                frames = frames as u32,
                pending = crate::pipeline::making(),
                dropped_count,
                indirect_count,
                "capture: render interval totals"
            );
        }
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        let [spent, full] = [0, 1].map(|i| BUDGET_SPENT[i].swap(0, Ordering::Relaxed));
        tracing::debug!(
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame \
             by records clamped for their own draw (alone or replayed); the most of a list's indirect budget one run spent {:.2}%, \
             {full} runs spent all of it (their later records ran empty)",
            spent as f64 * 100.0 / f64::from(crate::indirect::BUDGET),
        );
        #[cfg(feature = "diagnostics")]
        {
            let [largest, over] = GATHER_ASKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
            tracing::debug!(
                "FinalGather 1D requests sampled on list reuse before clamping: largest {largest} groups, {over} above the {} group limit",
                crate::indirect::SPLIT * crate::indirect::PART,
            );
        }
        {
            let n = CLAMP_NOTES.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
            tracing::debug!(
                "indirect records the clamp bounded per frame: for their own execution {:.1}, the counts of {:.2} of them \
                 changed (bounds or budget)",
                n[1],
                n[0],
            );
        }
        {
            let m = |i: usize| crate::shadow::MAPPED[i].load(Ordering::Relaxed);
            let c = |i: usize| SCRATCH_ON_CARD[i].load(Ordering::Relaxed);
            tracing::debug!(
                "buffers in the card's memory that the CPU maps (GPU upload heaps), since the start: windows outside buffers \
                 {} MB alive ({} made, {} left in the PC's memory for room), {} declarations of \
                 shader writes to them (the CPU reads those over the bus); list scratch {} chunks {} MB",
                m(0) >> 20,
                m(1),
                m(2),
                m(3),
                c(0),
                c(1) >> 20
            );
            let r = crate::shadow::MAPPED_READ.each_ref().map(|r| r.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
            tracing::debug!(
                "  read by the CPU from copies mapped in the card's memory (write-combined, over the bus; each megabyte \
                 costs some tens of milliseconds), MB per frame: snapshots of declared ranges {:.3}, the compare after \
                 the card {:.3}, the landing's merges {:.3}, diagnostics {:.3}",
                r[0],
                r[1],
                r[3],
                r[4],
            );
        }
        {
            let r = crate::shadow::RACE.each_ref().map(|r| r.swap(0, Ordering::Relaxed));
            tracing::debug!(
                "  shader-written bytes at risk since the last line (each kind warned the first 8 times): declared ranges \
                 released while a flight in the air still declared them {} (diagnostics builds), released twice by one \
                 landing {}, snapshots given back with parts not yet taken {}, compares or merges that \
                 found no snapshot {}, merges left with title memory not there {}; snapshot parts taken {}; \
                 4 KiB pieces of our writes into title memory that failed {}",
                r[0],
                r[1],
                r[2],
                r[4],
                r[5],
                r[6],
                r[7],
            );
        }
        late_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::queues::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::safecopy::steps_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::fillclose::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::constcheck::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::passrec::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::descriptor::stage::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::list::dispatch_x_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::skinstat::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::nullviews::line(frames);
        crate::overlay::perf::second(card_clock_line(frames, ms), copy_mb);
        crate::hostmem::second();
        crate::heaps::second();
        crate::heapfeed::line(frames);
        crate::shadow::object_direct_line(frames);
        copy_line(frames);
        presents_ahead_line();
        crate::shadow::back_line(frames);
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if passes + compares > 0.0 {
                tracing::debug!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up, {compares:.0} compare passes"
                );
            }
        }
        {
            #[cfg(feature = "diagnostics")]
            crate::texture::unfed_line(frames);
            let [changes, waiting, under_way] = [0, 1, 2].map(|i| {
                crate::watch::REMAPS[i].swap(0, Ordering::Relaxed) as f64 / [1.0, 1e3, 1e3][i] / frames
            });
            if changes > 0.0 {
                let [maps, mapped, unmaps, unmapped, cuts, again, faults, late, section, place, singly, joined] =
                    crate::watch::VIEW_CALLS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::debug!(
                    "changes of title memory's mapping per frame: {changes:.0}, {waiting:.1} ms of them waiting for reads in place, \
                     {under_way:.1} ms under way (each holds the bytes it changes); views mapped {maps:.1} showing {mapped:.1} \
                     pages, taken away {unmaps:.1} showing {unmapped:.1} pages, of them {cuts:.1} for a part only ({again:.1} \
                     pages mapped again) and {joined:.1} to be mapped again as part of a longer view; views that \
                     ended short of the pages asked for: {section:.1} at a page of another section, {place:.1} at a page not at the next place of the section, {singly:.1} pages \
                     mapped one by one over placeholders that would not join; title threads' faults in such a gap: \
                     {faults:.2} waited out, {late:.2} that found the address mapped again; views alive now {}",
                    crate::watch::VIEWS_ALIVE.load(Ordering::Relaxed)
                );
            }
            // The layer's allocator makes no such changes: its own line.
            crate::pager::line(frames);
            crate::mips::line(frames);
            crate::slotfree::line(frames);
            #[cfg(feature = "diagnostics")]
            crate::shows::line();
            #[cfg(feature = "diagnostics")]
            crate::tableslots::line(frames);
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        let [picked_views, picked_copies] =
            [0, 1].map(|i| crate::draw::HEAP_PASS_VIEWS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            self.intervals_line();
            crate::submitahead::line(frames);
            crate::reflex::line();
            #[cfg(feature = "diagnostics")]
            crate::descriptor::makings_line();
            #[cfg(feature = "diagnostics")]
            tracing::debug!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            {
                use crate::shadow::SMALL;
                let taken: [f64; 2] = std::array::from_fn(|i| SMALL[1 + i].swap(0, Ordering::Relaxed) as f64 / frames);
                let merge: [f64; 4] =
                    std::array::from_fn(|i| crate::shadow::MERGE_SETTLES[i].swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::debug!(
                    "small title buffers' copies (under the least size of a copy in the card's memory) alive: {} in the \
                     PC's memory; per frame: {:.0} asked for in the card's memory, {:.0} in the PC's memory only; \
                     settles asked by the merge of title bytes under flights' writes, per frame, by why: not \
                     write-watched {:.2}, the journal could not say {:.2}, no snapshot {:.2}, too many changed runs for \
                     copies in the card's memory {:.2}",
                    SMALL[0].load(Ordering::Relaxed),
                    taken[0],
                    taken[1],
                    merge[0],
                    merge[1],
                    merge[2],
                    merge[3],
                );
            }
            {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::debug!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
            }
            crate::made::log(frames);
            crate::allocators::log(frames);
            {
                let why = [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_PASS_WHY[i].swap(0, Ordering::Relaxed) as f64 / frames);
                let freed = [0, 1].map(|i| crate::descriptor::host::FREED_SLOTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
                // The sweep is a diagnostics build's (`crate::draw`'s pass).
                #[cfg(feature = "diagnostics")]
                let sweep = {
                    let found = [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_SWEEP_FOUND[i].load(Ordering::Relaxed));
                    format!(
                        "{:.0} as the sweep's share; slots the sweep found changed that none of those had named, so far: {} \
                         whose view had ended, {} whose memory has no copy any more, {} with a copy where there was none, {} \
                         with another copy, {} reading another range of the same copy",
                        why[4], found[0], found[1], found[2], found[3], found[4],
                    )
                };
                #[cfg(not(feature = "diagnostics"))]
                let sweep = "no sweep in this build";
                tracing::debug!(
                    "buffer views picked by index, looked at per frame by what named them: {:.0} written, {:.0} whose \
                     view a release ended, {:.0} whose memory's host copies changed, {:.0} in a pass over all of them, \
                     {sweep}; view slots the title freed per frame: {:.0}, {:.0} of them holding a buffer view (named as \
                     written)",
                    why[0],
                    why[1],
                    why[2],
                    why[3],
                    freed[0],
                    freed[1],
                );
            }
            tracing::debug!(
                "heap buffer views picked by index per frame: {picked:.1} passes, {picked_ms:.1} ms, {picked_views:.0} \
                 buffer views looked at, {picked_copies:.0} host copies refreshed; texture slots written so far: {placed} \
                 placed, {objects} of objects; buffer views left null as the host would refuse them, so far: {refused}",
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed),
                refused = crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
            );
            tracing::debug!(
                "depth textures with unordered access, so far: {du0} made, bound as depth {du1} times, cleared as depth \
                 {du2} times, unordered views refused {du3} times; depth twins: {} alive, {} depth textures left without \
                 one; per frame: twin copies {twin_to_depth:.1} into depth textures and {twin_to_colour:.1} into twins, \
                 depth planes drawn from their twins {planes:.1}; depth planes not given back to a twin, so far: {}",
                crate::resource::TWINS[0].load(Ordering::Relaxed),
                crate::resource::TWINS[1].load(Ordering::Relaxed),
                crate::resource::PLANES[1].load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
            );
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} ms preparing: copies {copy_ms:.1} ms {copy_mb:.1} MB; {gpu:.1} ms \
                 on the GPU; {back_ms:.1} ms copying back {back_mb:.1} MB), {draws:.0} draws/frame; dropped per frame: \
                 {dropped:.0} without a host pipeline ({making} being made), {indirect:.0} indirect executions",
                making = crate::pipeline::making(),
            );
            crate::cardzones::report();
            if let Some(report) = ON_EVERY_REPORT.get() {
                report();
            }
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                let reports = ON_REPORT.lock().unwrap_or_else(|e| e.into_inner()).clone();
                for report in reports {
                    report();
                }
                self.plots.taken(&TAKEN_BY_LINES);
                for (why, n) in drops.iter().take(40) {
                    tracing::debug!(
                        "draws dropped without a host pipeline: {:.1} a frame, {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let text = format!(" | larp {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("larp-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows `shown`, a title texture's host copy, as frame `frame` (saved
    /// if captures are on), with the planes `over` laid over it in their
    /// order (`crate::planes`); the window's picture has the size of the
    /// largest of them. The title has handed them to the display, which
    /// on the host is the common layout (`crate::barriers`): the copy and
    /// the draws read them there, bracketed like any of the layer's own at
    /// a submission if they are not. `None` if nothing was shown; else, in
    /// diagnostics builds, whether the frame was black.
    pub(crate) fn present(
        &self,
        shown: &crate::resource::HostTexture,
        over: &[std::sync::Arc<crate::resource::HostTexture>],
        frame: u64,
    ) -> Option<bool> {
        let _zone = larp_tracy::zone!("present: copy and Present");
        let texture = &shown.texture;
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let Some(format) = swap_format(desc.Format) else {
            tracing::warn!(format = desc.Format.0, "present: a picture of this format cannot be presented");
            return None;
        };
        // The planes laid over the first, each with the format it is read
        // in: its own as the window has it.
        let over: Vec<(&crate::resource::HostTexture, DXGI_FORMAT, u32, u32)> = over
            .iter()
            .filter_map(|plane| {
                // SAFETY: a live resource.
                let of = unsafe { plane.texture.GetDesc() };
                let Some(viewed) = swap_format(of.Format) else {
                    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !ONCE.swap(true, Ordering::Relaxed) {
                        tracing::warn!(format = of.Format.0, "present: a plane of this format is not shown (said once)");
                    }
                    return None;
                };
                Some((&**plane, viewed, of.Width as u32, of.Height))
            })
            .collect();
        // The scene plane sets the presentation size. Overlay planes, including
        // the Series S 4K UI, are sampled at that size when composed.
        let size @ [width, height] = [desc.Width as u32, desc.Height];
        if !over.is_empty() {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                tracing::debug!(
                    first = ?size,
                    over = ?over.iter().map(|plane| (plane.2, plane.3)).collect::<Vec<_>>(),
                    frame,
                    "present: the title presents more than one plane; the later ones are blended over the first"
                );
            }
        }
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if WINDOW_LOST.load(Ordering::Acquire) {
            return None;
        }
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "swap chain: not made");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        // Issue #96: if the HWND was destroyed under the swap chain (session change, a close
        // that reached the title's own procedure), end the run instead of running on as a
        // headless zombie process; #267: through the title's ending, not `process::exit`.
        if !p.hwnd.0.is_null() {
            // SAFETY: Win32 IsWindow accepts any HWND value safely.
            let alive = unsafe { windows::Win32::UI::WindowsAndMessaging::IsWindow(Some(p.hwnd)).as_bool() };
            if !alive {
                let hwnd = p.hwnd;
                finish_window_loss(presenter, &WINDOW_LOST, || window_gone(hwnd));
                return None;
            }
        }
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            // Advance the target-view epoch strictly before `ResizeBuffers`
            // releases the old back buffers (`self.presenter` is locked).
            invalidate_target_views();
            crate::dlssfg::before_resize();
            crate::framewarp::before_resize();
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(buffers(), width, height, format, swap_chain_flags())
            };
            match resized {
                Ok(()) => {
                    (p.width, p.height, p.format) = (width, height, format);
                    let was = SWAPCHAIN_SIZE.swap(
                        (u64::from(width) << 32) | u64::from(height),
                        Ordering::AcqRel,
                    );
                    let (was_w, was_h) = (was >> 32, was & 0xFFFF_FFFF);
                    let shown = SHOWN_IN.load(Ordering::Acquire);
                    // Another aspect: a borderless window fits it again on its own thread.
                    if was != 0
                        && shown != 0
                        && u64::from(width) * was_h != u64::from(height) * was_w
                    {
                        post_refit(HWND(shown as *mut std::ffi::c_void));
                    }
                    crate::hdr::apply_swap_chain(&p.swap_chain, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "swap chain: buffers made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain: not resized");
                    return None;
                }
            }
        }
        // Select one scene for generation, both warp paths, readbacks and direct
        // presentation. The title keeps its unmodified image and temporal history.
        let enhanced = crate::dlss::nr::present(self, shown, size, format);
        let shown = enhanced.as_deref().unwrap_or(shown);
        let texture = &shown.texture;
        // Frame generation shows the frame itself, behind the frames it
        // generates before it, unless the frame is read back at once.
        let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
        let laid: Vec<crate::dlssfg::Over> = over.iter().map(|plane| (plane.0, plane.1)).collect();
        let xefg = crate::xefg::presents();
        let dlssfg_t0 = std::time::Instant::now();
        let dlssfg_presented = !xefg && crate::dlssfg::present(self, &p.swap_chain, shown, &laid, size, size, format, read_now);
        note_hitch_us(HITCH_DLSSFG, dlssfg_t0.elapsed().as_micros() as u64);
        if dlssfg_presented {
            p.meter.frame(p.hwnd);
            return Some(false);
        }
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            let mut air = 0;
            let slot = if late() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                air = p.ahead.iter().filter(|(_, flown)| *flown > finished).count() as u64;
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            if let Some(scene) = enhanced.as_ref() {
                copy.hold(Box::new(scene.clone()));
            }
            copy.note_gpu_work();
            let list = &copy.list;
            // Its card time under its own name; it goes with the
            // submission made of it below (`crate::cardzones::layer`).
            crate::cardzones::layer(list, false, "layer: the present's copy");
            // The picture: the first plane, then the others over it. With
            // planes drawn, a saved frame is read from the picture.
            let drawn = !over.is_empty();
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                list.ResourceBarrier(&[transition(&back, *state, next)]);
                *state = next;
            };
            to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
            // Experimental native Frame Warp: runs strictly on the HUDless 3D
            // scene before `planes::record` and `overlay::record` composite the
            // HUD/UI unwarped on top.
            let sl_warped = crate::dlssfg::take_streamline_warped();
            let direct_warped = if sl_warped.is_none() && !xefg && crate::framewarp::active() {
                crate::dlssfg::take_for_framewarp().and_then(|fw_in| {
                    let mut work = crate::framewarp::WarpWork::default();
                    let target = crate::framewarp::record_warp(
                        self,
                        list,
                        shown,
                        size,
                        format,
                        &fw_in,
                        crate::framewarp::WarpPath::Direct,
                        &mut work,
                    );
                    let res = target.and_then(|_| work.output.clone());
                    copy.hold(Box::new((fw_in.depth, work)));
                    res
                })
            } else {
                None
            };
            let copy_src = sl_warped.as_ref().or(direct_warped.as_ref()).unwrap_or(texture);
            let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
            for plane in &over {
                let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_SHADER_RESOURCE);
                read.extend(there);
                unread.extend(from);
            }
            crate::barriers::record_textures(list, &read);
            list.CopyResource(&back, copy_src);
            if let Some(ref w) = sl_warped {
                copy.hold(Box::new(w.clone()));
            }
            if xefg {
                if let Some(inputs) = crate::xefg::tag(list, texture, D3D12_RESOURCE_STATE_COPY_SOURCE, [width, height]) {
                    copy.hold(Box::new(inputs));
                }
            }
            if drawn {
                to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                for plane in &over {
                    crate::planes::record(self, list, &back, size, format, &plane.0.texture, plane.1, true);
                }
            }
            let capture = crate::capture::wanted(frame)
                .then(|| {
                    if drawn && !crate::capture::scene_only() {
                        to(&mut state, D3D12_RESOURCE_STATE_COPY_SOURCE);
                        crate::capture::read_back(&self.device, list, &back)
                    } else {
                        crate::capture::read_back(&self.device, list, texture)
                    }
                })
                .flatten();
            // The layer's panel over the frame, if one shows (expects and leaves `back` in COPY_DEST).
            // When the overlay is hidden, skip the redundant `state -> COPY_DEST` barrier and
            // transition directly `state -> PRESENT` below.
            let overlay = if crate::overlay::shown() {
                if state != D3D12_RESOURCE_STATE_COPY_DEST {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                }
                crate::overlay::record(self, list, &back, format, width, height)
            } else {
                None
            };
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() { None } else { crate::capture::probe(&self.device, list, texture) };
            // Diagnostics: rows for the pass recorder's flash detector.
            #[cfg(feature = "diagnostics")]
            let rows = crate::passrec::rows(list, texture, frame);
            crate::barriers::record_textures(list, &unread);
            if state != D3D12_RESOURCE_STATE_PRESENT {
                list.ResourceBarrier(&[transition(&back, state, D3D12_RESOURCE_STATE_PRESENT)]);
            }
            crate::cardzones::layer_close(list);
            copy.close();
            let flown = match slot {
                Some(i) => {
                    let flown = self.execute_own(copy);
                    p.ahead[i].1 = flown;
                    flown
                }
                None => {
                    self.execute(&[copy]);
                    0
                }
            };
            #[cfg(feature = "diagnostics")]
            crate::passrec::rows_sent(rows, flown);
            if let Some(panel) = overlay {
                // Until the list that copies from it has run.
                retire(panel);
            }
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            {
                let _zone = larp_tracy::zone!("swap chain Present");
                let called = std::time::Instant::now();
                #[cfg(windows)]
                leave_dxgi_fullscreen(&p.swap_chain);
                if xefg {
                    crate::xefg::before_present();
                }
                let (sync_interval, flags) = present_params();
                let present_t0 = std::time::Instant::now();
                presented(p.swap_chain.Present(sync_interval, flags));
                note_hitch_us(HITCH_PRESENT, present_t0.elapsed().as_micros() as u64);
                if xefg {
                    crate::xefg::after_present();
                }
                if flown != 0 {
                    present_ahead(flown, air, called.elapsed());
                }
            }
            p.meter.frame(p.hwnd);
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// Graphics queue timestamp frequency in Hz for GPU timing passes (`framewarp`).
    pub(crate) fn graphics_timestamp_frequency(&self) -> Option<u64> {
        // SAFETY: live graphics command queue.
        unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency().ok() }.filter(|&f| f > 0)
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let mut factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            // Adapted from readmet3xt-lab/Beer-by-Foxhound b001b2f (GPL-3.0-or-later).
            // Streamline's proxy may accept the association without forwarding it.
            #[cfg(windows)]
            let plain = factory.clone();
            // Intel's XeSS frame generation swap chain when requested (`LARP_XESS_FG=2..4`);
            // otherwise Streamline's factory proxy, else our plain swap chain.
            if !crate::xefg::on() {
                if let Some(proxy) = crate::streamline::upgrade_factory(&factory) {
                    factory = proxy;
                }
            }
            // Presents that the screen's refresh does not hold, where the
            // system has them ([`TEARING`]).
            let mut tearing = windows::core::BOOL(0);
            let asked = factory.cast::<IDXGIFactory5>().and_then(|f| {
                f.CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    std::ptr::from_mut(&mut tearing).cast(),
                    std::mem::size_of::<windows::core::BOOL>() as u32,
                )
            });
            let no_tearing = std::env::var("LARP_NO_TEARING")
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"));
            let oversized = {
                use windows::Win32::Graphics::Gdi::{
                    GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
                };
                let _dpi = PerMonitorDpiAwareness::enter();
                let mut monitor =
                    MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
                if GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut monitor)
                    .as_bool()
                {
                    let m = monitor.rcMonitor;
                    let mw = u32::try_from(m.right - m.left).unwrap_or(0);
                    let mh = u32::try_from(m.bottom - m.top).unwrap_or(0);
                    mw > 0 && mh > 0 && (width > mw || height > mh)
                } else {
                    false
                }
            };
            TEARING.store(
                !no_tearing && !oversized && asked.is_ok() && tearing.as_bool(),
                Ordering::Relaxed,
            );
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: buffers(),
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: swap_chain_flags().0 as u32,
                ..Default::default()
            };
            let swap_chain = if let Some(intel) =
                crate::xefg::swap_chain(&factory, &self.device, &self.queues[crate::queues::GRAPHICS], hwnd, &desc)
            {
                intel
            } else {
                factory
                    .CreateSwapChainForHwnd(&self.queues[crate::queues::GRAPHICS], hwnd, &desc, None, None)?
                    .cast::<IDXGISwapChain3>()?
            };
            crate::hdr::apply_swap_chain(&swap_chain, format);
            // DXGI's own Alt+Enter puts the swap chain into its full-screen
            // state, where a flip-model swap chain presents nothing until
            // its buffers are made again for the screen; ours follow the
            // title's picture. The layer takes the key itself
            // ([`alt_enter`]). Address the proxy directly, even if GetParent
            // reports the plain factory or fails.
            if let Err(e) = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER) {
                tracing::warn!(error = %e, "window: could not disable Alt+Enter on the swap chain factory");
            }
            #[cfg(windows)]
            if plain.as_raw() != factory.as_raw()
                && let Err(e) = plain.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER)
            {
                tracing::warn!(error = %e, "window: could not disable Alt+Enter on the system DXGI factory");
            }
            // XeSS creates its own swap chain and can have a separate parent.
            if crate::xefg::on()
                && let Ok(parent) = swap_chain.GetParent::<IDXGIFactory1>()
                && parent.as_raw() != factory.as_raw()
                && let Err(e) = parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER)
            {
                tracing::warn!(error = %e, "window: could not disable Alt+Enter on the swap chain parent");
            }
            SWAPCHAIN_SIZE.store(
                (u64::from(width) << 32) | u64::from(height),
                Ordering::Release,
            );
            SHOWN_IN.store(hwnd.0 as usize, Ordering::Release);
            // Apply startup window mode asynchronously via PostMessageW to the
            // window thread so we never deadlock the Win32 message loop from
            // the render thread. Defaults to borderless fullscreen unless
            // windowed was requested via settings or LARP_DISPLAY_MODE.
            let asked = DISPLAY_ASKED.load(Ordering::Acquire);
            let env_mode = std::env::var("LARP_DISPLAY_MODE").ok();
            if startup_borderless(asked, env_mode.as_deref()) {
                let _ = PostMessageW(
                    Some(hwnd),
                    WM_APP_BORDERLESS,
                    WPARAM(usize::from(ASKED_BORDERLESS)),
                    LPARAM(0),
                );
                tracing::info!("display mode: borderless fullscreen queued");
            } else {
                tracing::info!("display mode: windowed");
            }
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(
                width,
                height,
                format = format.0,
                tearing = TEARING.load(Ordering::Relaxed),
                vsync = vsync_requested(),
                sync_interval = present_params().0,
                "swap chain: presenting to a window"
            );
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
                meter: Meter::new(),
            })
        }
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// The window the swap chain shows the picture in; 0 before there is one.
static SHOWN_IN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The title hooks every window it creates. Only a close of the presentation
/// window ends the run. Before the first frame, accept visible root windows.
pub fn closes_game_window(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize) -> bool {
    is_close_message(message, wparam)
        && close_target(hwnd as usize, SHOWN_IN.load(Ordering::Acquire), || {
            let window = HWND(hwnd);
            // SAFETY: Win32 inspects the window handle without dereferencing it here.
            unsafe { IsWindowVisible(window).as_bool() && GetAncestor(window, GA_ROOTOWNER) == window }
        })
}

fn is_close_message(message: u32, wparam: usize) -> bool {
    message == WM_CLOSE || (message == WM_SYSCOMMAND && wparam & 0xfff0 == SC_CLOSE as usize)
}

fn close_target(hwnd: usize, shown: usize, visible_root: impl FnOnce() -> bool) -> bool {
    hwnd != 0 && (hwnd == shown || (shown == 0 && visible_root()))
}

static WINDOW_LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Publish the lost state while present is serialized, then release the
// presenter before entering lifecycle code that might need GPU locks.
fn finish_window_loss<T>(
    presenter: std::sync::MutexGuard<'_, T>,
    lost: &std::sync::atomic::AtomicBool,
    end: impl FnOnce(),
) {
    let first = !lost.swap(true, Ordering::AcqRel);
    drop(presenter);
    if first {
        end();
    }
}

#[cfg(test)]
mod window_close_tests {
    use super::*;

    #[test]
    fn only_the_presentation_window_ends_the_run() {
        assert!(close_target(5, 5, || unreachable!()));
        assert!(!close_target(4, 5, || unreachable!()));
        assert!(!close_target(0, 0, || unreachable!()));
        assert!(close_target(5, 0, || true));
        assert!(!close_target(4, 0, || false));
    }

    #[test]
    fn window_loss_ends_once_outside_the_presenter_lock() {
        let presenter = Mutex::new(());
        let lost = std::sync::atomic::AtomicBool::new(false);
        let mut calls = 0;
        for _ in 0..2 {
            finish_window_loss(presenter.lock().unwrap(), &lost, || {
                assert!(presenter.try_lock().is_ok());
                assert!(lost.load(Ordering::Acquire));
                calls += 1;
            });
        }
        assert_eq!(calls, 1);
    }

    #[test]
    fn direct_and_user_close_messages_agree() {
        assert!(is_close_message(WM_CLOSE, 0));
        assert!(is_close_message(WM_SYSCOMMAND, SC_CLOSE as usize));
        assert!(is_close_message(WM_SYSCOMMAND, SC_CLOSE as usize | 3));
        assert!(!is_close_message(WM_SYSCOMMAND, SC_KEYMENU as usize));
        assert!(!is_close_message(WM_KEYDOWN, SC_CLOSE as usize));
        assert!(!is_close_message(WM_NCDESTROY, 0));
    }
}

/// What ends the run when the window the picture is shown in is gone
/// ([`window_gone`]): the runtime's (`larp-hle` lifecycle: the title
/// suspended as the console ends it, the pipeline cache saved, the process
/// terminated).
static ON_WINDOW_GONE: OnceLock<fn()> = OnceLock::new();

/// Sets what ends the run when the window the picture is shown in is gone.
pub fn on_window_gone(end: fn()) {
    let _ = ON_WINDOW_GONE.set(end);
}

/// The window the picture is shown in was destroyed under the swap chain
/// (issue #96: a session change, a close that reached the title's own
/// procedure): the run ends rather than going on as a headless process.
/// Not through `std::process::exit`, whose DLL teardown runs while
/// Streamline's frame generation threads still use what it tears down
/// (issue #267: an access violation in nvngx_dlssg after the window
/// closed): the runtime's ending ([`on_window_gone`]) suspends the title
/// and terminates the process; with none set, the pipeline cache is saved
/// and the process terminated here. Once; returns at once, and the presents
/// meanwhile show nothing.
fn window_gone(hwnd: HWND) {
    tracing::error!(?hwnd, "present: game window handle is no longer valid; ending the title");
    match ON_WINDOW_GONE.get() {
        Some(end) => end(),
        None => {
            crate::pipeline::save_pipeline_cache();
            use windows::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
            // SAFETY: ends our own process, with no DLL teardown.
            let _ = unsafe { TerminateProcess(GetCurrentProcess(), 1) };
        }
    }
}

/// The DPI of the monitor the picture's window is on, and the height of the
/// window's client area in that monitor's pixels: for the size of what the
/// layer draws over the picture (`crate::overlay`). Asked as a thread that
/// knows each monitor's DPI, whatever the process declared of itself (one
/// that declared nothing is told 96 and a client area scaled to match).
pub(crate) fn shown_dpi() -> Option<(u32, u32)> {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
    use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    #[link(name = "shcore")]
    unsafe extern "system" {
        fn GetDpiForMonitor(monitor: *mut std::ffi::c_void, kind: u32, x: *mut u32, y: *mut u32) -> i32;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR: isize = -4;
    /// `MDT_EFFECTIVE_DPI`.
    const EFFECTIVE: u32 = 0;
    let hwnd = HWND(SHOWN_IN.load(Ordering::Acquire) as *mut _);
    if hwnd.0.is_null() {
        return None;
    }
    // SAFETY: plain queries of a window of this process; the thread's
    // context is put back as it was.
    unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let (mut x, mut y) = (0u32, 0u32);
        let asked = GetDpiForMonitor(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST).0, EFFECTIVE, &mut x, &mut y);
        let mut client = RECT::default();
        let sized = GetClientRect(hwnd, &mut client);
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        (asked >= 0 && y > 0 && sized.is_ok() && client.bottom > client.top).then(|| (y, (client.bottom - client.top) as u32))
    }
}

// The window thread only requests a check. Keep DXGI calls on the presenter
// thread, with just one relaxed load on frames without window events.
#[cfg(windows)]
static CHECK_FULLSCREEN: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
fn exclusive_after_event(pending: &AtomicBool, query: impl FnOnce() -> Option<bool>) -> bool {
    if !pending.load(Ordering::Relaxed) {
        return false;
    }
    pending.store(false, Ordering::Relaxed);
    query() == Some(true)
}

#[cfg(windows)]
fn leave_dxgi_fullscreen(swap_chain: &IDXGISwapChain3) {
    let exclusive = exclusive_after_event(&CHECK_FULLSCREEN, || {
        let mut full = windows::core::BOOL(0);
        // SAFETY: a live swap chain and a writable BOOL. Request no output interface.
        unsafe { swap_chain.GetFullscreenState(Some(&mut full), None) }.ok()?;
        Some(full.as_bool())
    });
    if !exclusive {
        return;
    }
    // SAFETY: the presenter owns the swap chain. Windowed mode takes no target.
    match unsafe { swap_chain.SetFullscreenState(false, None) } {
        Ok(()) => tracing::info!("display mode: left DXGI exclusive fullscreen"),
        Err(e) => tracing::warn!(error = %e, "display mode: could not leave DXGI exclusive fullscreen"),
    }
}

/// The result of a swap chain's Present: one other than plain success is
/// said once for each result, since a swap chain that shows nothing says
/// why only there.
pub(crate) fn presented(result: windows::core::HRESULT) {
    crate::overlay::perf::presented();
    if result.0 == 0 {
        return;
    }
    static SAID: Mutex<Vec<i32>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&result.0) {
        said.push(result.0);
        tracing::warn!(
            result = format_args!("{:#010x}", result.0 as u32),
            message = %result.message(),
            "swap chain: Present did not plainly succeed (said once per result)"
        );
    }
}

/// What a list notes as its last use of a texture for every use that
/// reads it ([`use_class`]): by shaders through a view (both shader read
/// states), by a depth view that writes no plane (the depth read state),
/// as a copy's or resolve's source. One for every read: a depth texture
/// one draw tests and another's shaders read is used the same way by
/// both.
pub(crate) const TEXTURE_READ: u32 = 0x20 | 0x40 | 0x80;

/// A use that needs legacy state `state` as a list notes it
/// (`HostList::uses`): the state for one that writes the texture,
/// [`TEXTURE_READ`] for one that reads it.
pub(crate) fn use_class(state: u32) -> u32 {
    if state & WRITE_STATES != 0 { state } else { TEXTURE_READ }
}

/// `state` without the bits a host texture's flags `flags` forbid: the
/// console lets the title name states its own resources allow (unordered
/// access on a depth target, whose host copy cannot have both).
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in seven runs, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::debug!(
                "card memory: the system changed its budget from {} MB to {} MB (frame {}); at the last look {} MB of \
                 the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Whether the host adapter is an AMD one (VendorId 0x1002): the alias
    /// pool's tiled copies are measured on other cards so far
    /// (larpcity/larp#5693).
    pub(crate) fn is_amd(&self) -> bool {
        larp_shader::emit::host_is_amd()
    }

    /// The host adapter's dedicated video memory in bytes (its physical
    /// size), or 0 where it cannot be asked. Unlike [`Self::video_memory`]'s
    /// budget this does not move with other processes or `--card-budget`.
    pub(crate) fn adapter_memory(&self) -> u64 {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .map_or(0, |d| d.DedicatedVideoMemory as u64)
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::debug!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    /// [`Host::shared_buffer`] for a taker that writes every byte it later
    /// reads: a piece of a heap of ours (`crate::heaps`), not zeroed; a
    /// committed one where none can be placed.
    #[track_caller]
    pub(crate) fn shared_scratch(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Shared,
            pool,
            size,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live buffer in memory the CPU maps, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                return Some((buffer, data.cast()));
            }
        }
        self.shared_buffer(pool, size)
    }

    /// A buffer in system memory the CPU maps and shaders read and write,
    /// counted in `pool` (`crate::hostmem`); committed, so zeroed.
    #[track_caller]
    pub(crate) fn shared_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        crate::made::at("shared buffer", size);
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &heap, b);
                    note_buffer("shared", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no shared buffer");
                None
            }
        }
    }

    /// A buffer in the card's memory that the CPU maps (write-combined, over
    /// the bus: the CPU should write it and not read it) and shaders read,
    /// if the host has such heaps (`GPUUploadHeapSupported`; a large BAR).
    /// Starts in the common state. Counted in `pool` (`crate::hostmem`).
    pub(crate) fn card_mapped_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.card_mapped_buffer_as(pool, size, false)
    }

    pub(crate) fn card_mapped_supported(&self) -> bool {
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: a plain query into a struct of its size.
            let asked = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            asked.is_ok() && options.GPUUploadHeapSupported.as_bool()
        })
    }

    /// [`Host::card_mapped_buffer`], with `uav` one shaders may also write
    /// (unordered access).
    pub(crate) fn card_mapped_buffer_as(
        &self,
        pool: Pool,
        size: u64,
        uav: bool,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        if !self.card_mapped_supported() {
            return None;
        }
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &heap, b);
                    note_buffer("mapped in the card's memory", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no buffer in the card's memory that the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn uav_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        crate::made::at("card buffer", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::hostmem::committed(pool, &heap, b);
                note_buffer("unordered access", b, size);
            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no unordered-access buffer");
                None
            }
        }
    }

    /// A shared (host RAM, L0 write-back) unordered-access buffer used only when
    /// local card memory is past its budget target (`crate::pieces` overflow).
    #[track_caller]
    pub(crate) fn shared_uav_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        crate::made::at("shared card buffer", size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a custom L0 shared UAV buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::hostmem::committed(pool, &heap, b);
                note_buffer("shared unordered access", b, size);
            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no shared unordered-access buffer");
                None
            }
        }
    }

    /// Title memory synchronized with enhanced barriers. Creating the buffer
    /// with an initial layout keeps copies and shader accesses in the same
    /// barrier model, including when a copy destination becomes a source in
    /// one ExecuteCommandLists scope.
    pub(crate) fn owned_title_buffer(
        &self,
        size: u64,
        placement: Option<(&ID3D12Heap, u64)>,
    ) -> Option<ID3D12Resource> {
        let device = self.device.cast::<ID3D12Device10>().ok()?;
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: a plain buffer, with a live heap for a placed allocation.
        let made = unsafe {
            if let Some((heap, offset)) = placement {
                device.CreatePlacedResource2(heap, offset, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, &mut buffer)
            } else {
                crate::made::at("card buffer", size);
                MADE[4].fetch_add(1, Ordering::Relaxed);
                MADE[5].fetch_add(size, Ordering::Relaxed);
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                device.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    None,
                    &mut buffer,
                ).map(|()| {
                    if let Some(buffer) = &buffer {
                        crate::hostmem::committed(Pool::Copies, &heap, buffer);
                        note_buffer("unordered access", buffer, size);
                    }
                })
            }
        };
        match made {
            Ok(()) => buffer,
            Err(error) => {
                tracing::warn!(%error, size, placed = placement.is_some(), "host buffers: no GPU-owned title buffer");
                None
            }
        }
    }

    /// [`Host::owned_title_buffer`]'s buffer reserved, its memory the tiles
    /// its caller maps (`crate::poolheap::map`) (larpcity/larp#5693).
    pub(crate) fn owned_title_buffer_reserved(&self, size: u64) -> Option<ID3D12Resource> {
        let device = self.device.cast::<ID3D12Device10>().ok()?;
        let desc = crate::poolheap::buffer_desc(size);
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: a plain reserved buffer; the out pointer is ours.
        let made = unsafe {
            device.CreateReservedResource2(
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                None,
                None::<&ID3D12ProtectedResourceSession>,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(error) => {
                tracing::warn!(%error, size, "host buffers: no reserved GPU-owned title buffer");
                None
            }
        }
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes (a multiple of
    /// 64 KiB) placed over the whole of a heap of its own in the card's
    /// memory, with the heap: the buffer's bytes are the heap's, so a
    /// further buffer placed in the heap shows the same bytes from another
    /// first byte ([`Host::uav_buffer_from`]). Zeroed, as a committed buffer
    /// is: the heap is new and made zeroed. The heap is counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn uav_buffer_in_heap(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, ID3D12Heap)> {
        crate::made::at("card buffer", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size.max(1),
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { self.device.CreateHeap(&desc, &mut heap) };
        let heap = match made.ok().and(heap) {
            Some(heap) => heap,
            None => {
                tracing::warn!(size, "host buffers: no heap in the card's memory for an unordered-access buffer");
                return None;
            }
        };
        crate::hostmem::heap(pool, &heap);
        let buffer = self.uav_buffer_from(&heap, 0, size)?;
        note_buffer("unordered access, over a heap of its own", &buffer, size);
        Some((buffer, heap))
    }

    /// [`Host::uav_buffer_in_heap`] in card memory the CPU maps
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`, where the host has it), the buffer
    /// mapped: what the CPU writes there the card reads in place, with no
    /// copy (`LARP_HEAP_DIRECT=1`, `crate::heapfeed`; LarpCity #5707). `None`
    /// where the host has no such heaps (Windows 11 before 24H2, or no large
    /// BAR), or one could not be made or mapped: the caller then makes the
    /// default one and feeds it through the copy queue.
    pub(crate) fn uav_buffer_in_mapped_heap(
        &self,
        pool: Pool,
        size: u64,
    ) -> Option<(ID3D12Resource, ID3D12Heap, *mut u8)> {
        if !crate::heapfeed::mapped_heap_allowed(self.card_mapped_supported()) {
            return None;
        }
        crate::made::at("card buffer", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size.max(1),
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { self.device.CreateHeap(&desc, &mut heap) };
        let Some(heap) = made.ok().and(heap) else {
            tracing::warn!(size, "host buffers: no heap in card memory the CPU maps for an unordered-access buffer");
            return None;
        };
        let buffer = self.uav_buffer_from(&heap, 0, size)?;
        let read = D3D12_RANGE::default();
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: a live buffer in a CPU-visible heap; nothing read back:
        // the range is empty, so the mapping is write-only over PCIe.
        if unsafe { buffer.Map(0, Some(&raw const read), Some(&mut data)) }.is_err() || data.is_null() {
            tracing::warn!(size, "host buffers: a buffer in card memory the CPU maps could not be mapped");
            return None;
        }
        crate::hostmem::heap(pool, &heap);
        note_buffer("unordered access, over a heap of its own the CPU maps", &buffer, size);
        Some((buffer, heap, data.cast()))
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes placed at byte
    /// `from` (a multiple of 64 KiB) of `heap`, a heap of
    /// [`Host::uav_buffer_in_heap`]'s: it takes no memory of its own and
    /// shows the heap's bytes from `from` on.
    pub(crate) fn uav_buffer_from(&self, heap: &ID3D12Heap, from: u64, size: u64) -> Option<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation in a live heap.
        let made =
            unsafe { self.device.CreatePlacedResource(heap, from, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, from, size, "host buffers: no unordered-access buffer placed in its heap");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (with
/// `LARP_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    let mut text = String::new();
    for (i, r) in runs.iter().enumerate() {
        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
        for (n, _) in notes.iter().rev().take(6).rev() {
            text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
        }
    }
    text
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads.
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`, `HostList::note_program`: with
/// device-removed data on).
fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    // Legacy and enhanced barriers (`ResourceBarrier`, `Barrier`): the
    // layer records both.
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| {
        *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER || *op == D3D12_AUTO_BREADCRUMB_OP_BARRIER
    };
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th.
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} ({}): {marker}", op_text(op)));
    }
    text
}

/// What a device-removed report says in place of the runtime's breadcrumbs
/// when device-removed data was off: its error for them then means only
/// that none were kept.
const DRED_OFF: &str = "; no GPU diagnostics requested. Enable GPU crash details in Settings > Advanced to collect DRED data.";

/// A breadcrumb command for a device-removed report: its number in the
/// runtime's enumeration and the list method that records it.
fn op_text(op: D3D12_AUTO_BREADCRUMB_OP) -> String {
    let name = match op {
        D3D12_AUTO_BREADCRUMB_OP_SETMARKER => "SetMarker",
        D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT => "BeginEvent",
        D3D12_AUTO_BREADCRUMB_OP_ENDEVENT => "EndEvent",
        D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED => "DrawInstanced",
        D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED => "DrawIndexedInstanced",
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT => "ExecuteIndirect",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCH => "Dispatch",
        D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION => "CopyBufferRegion",
        D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION => "CopyTextureRegion",
        D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE => "CopyResource",
        D3D12_AUTO_BREADCRUMB_OP_COPYTILES => "CopyTiles",
        D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE => "ResolveSubresource",
        D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW => "ClearRenderTargetView",
        D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW => "ClearUnorderedAccessView",
        D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW => "ClearDepthStencilView",
        D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER => "ResourceBarrier",
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEBUNDLE => "ExecuteBundle",
        D3D12_AUTO_BREADCRUMB_OP_PRESENT => "Present",
        D3D12_AUTO_BREADCRUMB_OP_RESOLVEQUERYDATA => "ResolveQueryData",
        D3D12_AUTO_BREADCRUMB_OP_BEGINSUBMISSION => "BeginSubmission",
        D3D12_AUTO_BREADCRUMB_OP_ENDSUBMISSION => "EndSubmission",
        D3D12_AUTO_BREADCRUMB_OP_ATOMICCOPYBUFFERUINT => "AtomicCopyBufferUINT",
        D3D12_AUTO_BREADCRUMB_OP_ATOMICCOPYBUFFERUINT64 => "AtomicCopyBufferUINT64",
        D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCEREGION => "ResolveSubresourceRegion",
        D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE => "WriteBufferImmediate",
        D3D12_AUTO_BREADCRUMB_OP_BUILDRAYTRACINGACCELERATIONSTRUCTURE => "BuildRaytracingAccelerationStructure",
        D3D12_AUTO_BREADCRUMB_OP_EMITRAYTRACINGACCELERATIONSTRUCTUREPOSTBUILDINFO => {
            "EmitRaytracingAccelerationStructurePostbuildInfo"
        }
        D3D12_AUTO_BREADCRUMB_OP_COPYRAYTRACINGACCELERATIONSTRUCTURE => "CopyRaytracingAccelerationStructure",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCHRAYS => "DispatchRays",
        D3D12_AUTO_BREADCRUMB_OP_INITIALIZEMETACOMMAND => "InitializeMetaCommand",
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEMETACOMMAND => "ExecuteMetaCommand",
        D3D12_AUTO_BREADCRUMB_OP_SETPIPELINESTATE1 => "SetPipelineState1",
        D3D12_AUTO_BREADCRUMB_OP_INITIALIZEEXTENSIONCOMMAND => "InitializeExtensionCommand",
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEEXTENSIONCOMMAND => "ExecuteExtensionCommand",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH => "DispatchMesh",
        D3D12_AUTO_BREADCRUMB_OP_BARRIER => "Barrier",
        D3D12_AUTO_BREADCRUMB_OP_BEGIN_COMMAND_LIST => "BeginCommandList",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCHGRAPH => "DispatchGraph",
        D3D12_AUTO_BREADCRUMB_OP_SETPROGRAM => "SetProgram",
        _ => "video or other",
    };
    format!("op {} {name}", op.0)
}

/// The kind of an allocation a page fault's report names (the runtime's
/// enumeration: a resource, a heap, a descriptor heap and so on).
fn allocation_kind(kind: D3D12_DRED_ALLOCATION_TYPE) -> String {
    let name = match kind {
        D3D12_DRED_ALLOCATION_TYPE_RESOURCE => "resource",
        D3D12_DRED_ALLOCATION_TYPE_HEAP => "heap",
        D3D12_DRED_ALLOCATION_TYPE_DESCRIPTOR_HEAP => "descriptor heap",
        D3D12_DRED_ALLOCATION_TYPE_QUERY_HEAP => "query heap",
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_QUEUE => "command queue",
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_ALLOCATOR => "command allocator",
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_LIST => "command list",
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_SIGNATURE => "command signature",
        D3D12_DRED_ALLOCATION_TYPE_PIPELINE_STATE => "pipeline state",
        D3D12_DRED_ALLOCATION_TYPE_PIPELINE_LIBRARY => "pipeline library",
        D3D12_DRED_ALLOCATION_TYPE_STATE_OBJECT => "state object",
        D3D12_DRED_ALLOCATION_TYPE_FENCE => "fence",
        _ => return format!("type {}", kind.0),
    };
    name.to_owned()
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Bound the work of scoping a NULL UAV wait. Repeated pieces of the
/// same resource need one wait. Fall back to the original global wait
/// for large sets instead of allocating or issuing a partial set.
fn scoped_inputs<T: Copy>(inputs: impl Iterator<Item = T>, key: impl Fn(T) -> usize) -> Option<smallvec::SmallVec<[T; 8]>> {
    let mut unique = smallvec::SmallVec::<[T; 8]>::new();
    for input in inputs {
        let id = key(input);
        if unique.iter().any(|&item| key(item) == id) {
            continue;
        }
        if unique.len() == unique.inline_size() {
            return None;
        }
        unique.push(input);
    }
    (!unique.is_empty()).then_some(unique)
}

/// Adapted from @frizzynero's Whiskey v0.1.2. The inputs are borrowed
/// from the submission, which holds the buffers or twins through execution.
pub(crate) fn order_uav_inputs<'a>(list: &ID3D12GraphicsCommandList, inputs: impl Iterator<Item = &'a ID3D12Resource>) {
    if crate::barriers::scoped_barriers()
        && let Some(unique) = scoped_inputs(inputs, |resource| resource.as_raw() as usize)
    {
        let barriers: smallvec::SmallVec<[_; 8]> = unique.into_iter().map(uav_barrier_for).collect();
        // SAFETY: open list, borrowed resources live through this call.
        unsafe { list.ResourceBarrier(&barriers) };
    } else {
        // SAFETY: open list, NULL orders all UAVs.
        unsafe {
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                ..Default::default()
            }]);
        }
    }
}

/// A resource-scoped legacy UAV barrier for `resource` (borrowing `resource`
/// for the duration of the `ResourceBarrier` call), avoiding a full-GPU
/// `pResource = NULL` pipeline drain.
pub(crate) fn uav_barrier_for(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(resource) }),
            }),
        },
    }
}

/// What the input side (`larp-hle` gameinput's mouse and keyboard) does
/// with a window message: `Some(result)` when it handled it (the procedure
/// returns that), `None` to go on.
pub type WindowInput = fn(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> Option<isize>;

static WINDOW_INPUT: std::sync::OnceLock<WindowInput> = std::sync::OnceLock::new();

/// Sets the input side's handler of window messages, once.
pub fn on_window_input(f: WindowInput) {
    let _ = WINDOW_INPUT.set(f);
}

/// For the procedure of a window (the title's, through `larp-hle`, or
/// ours), after [`alt_enter`]: what the input side made of `message`.
pub fn window_input(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> Option<isize> {
    WINDOW_INPUT.get().and_then(|f| f(hwnd, message, wparam, lparam))
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("larp-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if closes_game_window(hwnd.0, message, wparam.0)
        && let Some(end) = ON_WINDOW_GONE.get()
    {
        end();
        return LRESULT(0);
    }
    if alt_enter(hwnd.0, message, wparam.0, lparam.0) {
        return LRESULT(0);
    }
    if let Some(handled) = window_input(hwnd.0, message, wparam.0, lparam.0) {
        return LRESULT(handled);
    }
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// Private window message posted to the shown window to switch display mode
/// safely on its own Win32 message-loop thread.
const WM_APP_BORDERLESS: u32 = WM_APP + 0x4C;

/// Display mode requested by settings (`ask_display_mode`): 0 none yet,
/// 1 windowed, 2 borderless fullscreen.
static DISPLAY_ASKED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
const ASKED_WINDOWED: u8 = 1;
const ASKED_BORDERLESS: u8 = 2;

/// Whether the window should start in borderless fullscreen given any setting
/// (`DISPLAY_ASKED`) and `LARP_DISPLAY_MODE` environment variable. Defaults to
/// borderless fullscreen unless windowed is explicitly requested.
fn startup_borderless(asked: u8, env_mode: Option<&str>) -> bool {
    match asked {
        ASKED_WINDOWED => false,
        ASKED_BORDERLESS => true,
        _ => match env_mode.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("windowed" | "window" | "0") => false,
            _ => true,
        },
    }
}

/// Applies the requested display mode (`true` for borderless fullscreen over
/// the monitor, `false` for a framed window). Before the presentation window
/// exists it is remembered for startup; after, it switches live on the
/// window's own thread.
pub fn ask_display_mode(borderless: bool) {
    let asked = if borderless { ASKED_BORDERLESS } else { ASKED_WINDOWED };
    DISPLAY_ASKED.store(asked, Ordering::Release);
    let hwnd = SHOWN_IN.load(Ordering::Acquire);
    if hwnd != 0 {
        // SAFETY: posts to our presentation window; handled on its own thread (`alt_enter`).
        let _ = unsafe {
            PostMessageW(
                Some(HWND(hwnd as *mut std::ffi::c_void)),
                WM_APP_BORDERLESS,
                WPARAM(usize::from(asked)),
                LPARAM(0),
            )
        };
    }
}

/// Current live window mode string for the in-game settings menu.
pub fn display_mode_status() -> String {
    if SHOWN_IN.load(Ordering::Acquire) == 0 {
        return String::new();
    }
    if WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        "now: borderless fullscreen".to_owned()
    } else {
        "now: windowed".to_owned()
    }
}

/// For the procedure of a window (the title's, through `larp-hle`, or
/// ours), before anything else sees `message`: handles our display-mode
/// message, topmost Z-order maintenance on `WM_ACTIVATE`, and Alt+Enter in
/// the window the picture is shown in. Returns `true` when `message` was
/// consumed and should go no further. The swap chain is not touched: its
/// buffers keep the title's size and stretch to the window, as they do to
/// a window of any size, so neither the copy into them nor frame
/// generation (made for the picture's size) is told anything.
pub fn alt_enter(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> bool {
    let shown = SHOWN_IN.load(Ordering::Acquire);
    #[cfg(windows)]
    if shown != 0 && hwnd as usize == shown && matches!(message, WM_ACTIVATE | WM_SIZE) {
        CHECK_FULLSCREEN.store(true, Ordering::Relaxed);
    }
    if message == WM_APP_BORDERLESS && hwnd as usize == shown {
        if wparam == REFIT {
            refit_borderless(HWND(hwnd));
            return true;
        }
        let is_borderless = WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_some();
        let want_windowed = wparam == usize::from(ASKED_WINDOWED);
        if is_borderless == want_windowed {
            switch_borderless(HWND(hwnd));
        }
        return true;
    }
    let watched = matches!(
        message,
        WM_ACTIVATE | WM_SIZE | WM_DISPLAYCHANGE | WM_DPICHANGED | WM_WINDOWPOSCHANGED
    );
    let borderless = if watched && hwnd as usize == shown {
        WINDOWED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .filter(|w| w.hwnd == hwnd as usize)
            .map(|w| (w.topmost, w.letterboxed, w.monitor))
    } else {
        None
    };
    if let Some((topmost, letterboxed, monitor)) = borderless {
        let window = HWND(hwnd);
        let z_only = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER;
        // SAFETY: the shown window and the backdrop, on the shown window's
        // thread; Z-order, visibility and plain queries only.
        unsafe {
            match message {
                WM_ACTIVATE => {
                    let active = (wparam & 0xFFFF) != WA_INACTIVE as usize;
                    let minimized = (wparam >> 16) & 0xFFFF != 0;
                    if active {
                        if topmost {
                            let _ = SetWindowPos(window, Some(HWND_TOPMOST), 0, 0, 0, 0, z_only);
                        }
                        if letterboxed
                            && !minimized
                            && !IsIconic(window).as_bool()
                            && let Some(backdrop) = backdrop()
                        {
                            let _ = SetWindowPos(
                                backdrop,
                                Some(window),
                                0,
                                0,
                                0,
                                0,
                                z_only | SWP_SHOWWINDOW,
                            );
                        }
                    } else {
                        if topmost {
                            if let Some(backdrop) = backdrop() {
                                let _ = SetWindowPos(
                                    backdrop,
                                    Some(HWND_NOTOPMOST),
                                    0,
                                    0,
                                    0,
                                    0,
                                    z_only,
                                );
                            }
                            let _ = SetWindowPos(window, Some(HWND_NOTOPMOST), 0, 0, 0, 0, z_only);
                        }
                        if minimized {
                            hide_backdrop();
                        }
                    }
                }
                // A minimized game leaves no black monitor behind.
                WM_SIZE if wparam == SIZE_MINIMIZED as usize => hide_backdrop(),
                // Back from minimized: the activation came while still iconic,
                // so show the backdrop here. Not a refit: that would size the
                // window again and loop through WM_SIZE.
                WM_SIZE if letterboxed => {
                    if let Some(backdrop) = backdrop() {
                        let _ = SetWindowPos(
                            backdrop,
                            Some(window),
                            0,
                            0,
                            0,
                            0,
                            z_only | SWP_SHOWWINDOW,
                        );
                    }
                }
                // The title's own procedure may still move the window for these:
                // fit again once it has.
                WM_DISPLAYCHANGE | WM_DPICHANGED => post_refit(window),
                WM_WINDOWPOSCHANGED => {
                    use windows::Win32::Graphics::Gdi::{
                        MONITOR_DEFAULTTONEAREST, MonitorFromWindow,
                    };
                    if !IsIconic(window).as_bool()
                        && MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST).0 as isize != monitor
                    {
                        post_refit(window);
                    }
                }
                _ => {}
            }
        }
        return false;
    }
    // Alt held: bit 29 of the key's flags.
    const ALT: isize = 1 << 29;
    // The key was already down: a repeat.
    const REPEAT: isize = 1 << 30;
    const VK_RETURN: usize = 0x0D;
    let enter = match message {
        WM_SYSKEYDOWN => wparam == VK_RETURN,
        // The character the key makes, which the default procedure would
        // turn into the window menu's key.
        WM_SYSCHAR => wparam == usize::from(b'\r'),
        _ => false,
    };
    if !enter || lparam & ALT == 0 || hwnd as usize != shown {
        return false;
    }
    if message == WM_SYSKEYDOWN && lparam & REPEAT == 0 {
        switch_borderless(HWND(hwnd));
    }
    true
}

/// How a window was before [`switch_borderless`] made it cover its monitor.
struct Windowed {
    hwnd: usize,
    style: isize,
    ex_style: isize,
    placement: WINDOWPLACEMENT,
    /// Promoted to `HWND_TOPMOST` while active (composed flip or letterboxed).
    topmost: bool,
    /// Fitted inside its monitor with the black backdrop behind it.
    letterboxed: bool,
    /// The monitor it was fitted to (`HMONITOR` as a number).
    monitor: isize,
}

// SAFETY: a window's handle as a number and plain values.
unsafe impl Send for Windowed {}

static WINDOWED: Mutex<Option<Windowed>> = Mutex::new(None);
/// Packed swapchain dimensions `(width << 32) | height` for borderless aspect fitting.
static SWAPCHAIN_SIZE: AtomicU64 = AtomicU64::new(0);
/// Full-monitor black backdrop window behind a letterboxed borderless game window.
static BACKDROP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `WM_APP_BORDERLESS` parameter: fit an already borderless window again
/// ([`refit_borderless`]).
const REFIT: usize = 3;

/// Fits `(sw, sh)` inside `(mw, mh)` preserving aspect ratio; returns `(ox, oy, w, h)`.
/// Bars of at most 1% of the monitor's side are not kept: stretching that
/// little does not show, and a 1-3 px sliver (16:9 on a 1360x768 panel)
/// would only cost the window covering its monitor.
fn fit_aspect(mw: i32, mh: i32, sw: u32, sh: u32) -> (i32, i32, i32, i32) {
    if mw <= 0 || mh <= 0 || sw == 0 || sh == 0 {
        return (0, 0, mw, mh);
    }
    let (mw64, mh64, sw64, sh64) = (i64::from(mw), i64::from(mh), i64::from(sw), i64::from(sh));
    let lhs = mw64 * sh64;
    let rhs = mh64 * sw64;
    if lhs < rhs {
        let fit_h = ((lhs + sw64 / 2) / sw64) as i32;
        if (mh - fit_h) * 100 > mh {
            return (0, (mh - fit_h) / 2, mw, fit_h);
        }
    } else if lhs > rhs {
        let fit_w = ((rhs + sh64 / 2) / sh64) as i32;
        if (mw - fit_w) * 100 > mw {
            return ((mw - fit_w) / 2, 0, fit_w, mh);
        }
    }
    (0, 0, mw, mh)
}

/// The backdrop window, once made.
fn backdrop() -> Option<HWND> {
    let backdrop = BACKDROP.load(Ordering::Acquire);
    (backdrop != 0).then_some(HWND(backdrop as *mut std::ffi::c_void))
}

fn hide_backdrop() {
    if let Some(backdrop) = backdrop() {
        // SAFETY: our own backdrop window; on the thread that made it.
        let _ = unsafe { ShowWindow(backdrop, SW_HIDE) };
    }
}

/// Asks the shown window's thread to fit the borderless window again.
fn post_refit(hwnd: HWND) {
    // SAFETY: posts to our presentation window; handled on its own thread (`alt_enter`).
    let _ = unsafe { PostMessageW(Some(hwnd), WM_APP_BORDERLESS, WPARAM(REFIT), LPARAM(0)) };
}

extern "system" fn backdrop_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if message == WM_MOUSEACTIVATE {
        let shown = SHOWN_IN.load(Ordering::Acquire);
        if shown != 0 {
            // SAFETY: activates our own presentation window without activating the backdrop.
            let _ = unsafe { SetForegroundWindow(HWND(shown as *mut std::ffi::c_void)) };
        }
        return LRESULT(MA_NOACTIVATE as isize);
    }
    // SAFETY: default handling for the backdrop window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn ensure_backdrop() -> Option<HWND> {
    let existing = BACKDROP.load(Ordering::Acquire);
    if existing != 0 {
        return Some(HWND(existing as *mut std::ffi::c_void));
    }
    use windows::Win32::Graphics::Gdi::{BLACK_BRUSH, GetStockObject, HBRUSH};
    const CLASS: PCWSTR = w!("larp-backdrop");
    // SAFETY: creates a plain black non-activating popup window on the window's thread.
    unsafe {
        let instance = GetModuleHandleW(None).ok()?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(backdrop_proc),
            hInstance: instance.into(),
            hbrBackground: HBRUSH(GetStockObject(BLACK_BRUSH).0),
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            lpszClassName: CLASS,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let hwnd = CreateWindowExW(
            WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            CLASS,
            w!(""),
            WS_POPUP,
            0,
            0,
            0,
            0,
            None,
            None,
            Some(instance.into()),
            None,
        )
        .ok()?;
        BACKDROP.store(hwnd.0 as usize, Ordering::Release);
        Some(hwnd)
    }
}

/// What decides whether a borderless window stays a pixel short of its
/// monitor ([`Borderless::stays_short`]).
#[derive(Clone, Copy)]
struct Borderless {
    /// `LARP_BORDERLESS_EXACT`: always cover the whole monitor.
    exact: bool,
    /// `LARP_BORDERLESS_COMPOSED`: only on request. A window a pixel short
    /// shows the taskbar along the bottom row and squeezes the frame one row,
    /// so neither `LARP_NO_TEARING` (flip presents without `ALLOW_TEARING`
    /// never tear, Independent Flip included) nor a swap chain bigger than
    /// the monitor (DWM composes it anyway when it cannot scale it in
    /// hardware) turns it on.
    composed: bool,
    /// Running under Wine ([`on_wine`]).
    wine: bool,
}

impl Borderless {
    /// Whether the window stays a pixel short of its monitor (and topmost)
    /// so that DWM keeps it in Composed Flip. Never under Wine: there is no
    /// DWM, and winex11 marks a window full-screen (`_NET_WM_STATE_FULLSCREEN`)
    /// only if it covers its whole monitor.
    fn stays_short(self) -> bool {
        !self.exact && !self.wine && self.composed
    }
}

/// Temporarily overrides the calling thread's DPI awareness to Per-Monitor v2
/// while querying monitor bounds and placing a borderless window so Windows
/// display scaling (125%/150%/200%) uses exact physical monitor pixels.
struct PerMonitorDpiAwareness(isize);

impl PerMonitorDpiAwareness {
    fn enter() -> Self {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn SetThreadDpiAwarenessContext(context: isize) -> isize;
        }
        const PER_MONITOR_AWARE_V2: isize = -4;
        // SAFETY: changes only the current thread's DPI awareness; Drop restores it.
        Self(unsafe { SetThreadDpiAwarenessContext(PER_MONITOR_AWARE_V2) })
    }
}

impl Drop for PerMonitorDpiAwareness {
    fn drop(&mut self) {
        if self.0 != 0 {
            #[link(name = "user32")]
            unsafe extern "system" {
                fn SetThreadDpiAwarenessContext(context: isize) -> isize;
            }
            // SAFETY: self.0 is the previous context returned by enter().
            unsafe { SetThreadDpiAwarenessContext(self.0) };
        }
    }
}

/// Makes `hwnd` a borderless window over the monitor it is on, or, if it
/// is one, puts back its frame, place and size. On the window's thread.
fn switch_borderless(hwnd: HWND) {
    let _dpi = PerMonitorDpiAwareness::enter();
    use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
    // Not held while the window is moved: that sends it messages.
    let was = WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).take();
    // SAFETY: our caller's window, on its own thread; plain calls on it.
    unsafe {
        if let Some(was) = was.filter(|w| w.hwnd == hwnd.0 as usize) {
            hide_backdrop();
            SetWindowLongPtrW(hwnd, GWL_STYLE, was.style);
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, was.ex_style);
            let _ = SetWindowPlacement(hwnd, &was.placement);
            // The frame put back is drawn; clear HWND_TOPMOST if composed flip set it.
            let (z_after, flags) = if was.topmost {
                (Some(HWND_NOTOPMOST), SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER | SWP_FRAMECHANGED)
            } else {
                (None, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED)
            };
            let _ = SetWindowPos(hwnd, z_after, 0, 0, 0, 0, flags);
            tracing::info!("display mode: window restored to windowed");
            return;
        }
        let mut placement = WINDOWPLACEMENT { length: size_of::<WINDOWPLACEMENT>() as u32, ..Default::default() };
        let mut monitor = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
        if GetWindowPlacement(hwnd, &mut placement).is_err()
            || !GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut monitor).as_bool()
        {
            tracing::warn!("display mode: the window's place or its monitor is not known; staying windowed");
            return;
        }
        let style = GetWindowLongPtrW(hwnd, GWL_STYLE);
        let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let frame = WS_OVERLAPPEDWINDOW.0 as isize;
        let edges = (WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE).0 as isize;
        SetWindowLongPtrW(hwnd, GWL_STYLE, style & !frame);
        SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex_style & !edges);
        let Some(fit) = fit_borderless(hwnd) else {
            SetWindowLongPtrW(hwnd, GWL_STYLE, style);
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex_style);
            tracing::warn!("display mode: the window's monitor is not known; staying windowed");
            return;
        };
        *WINDOWED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Windowed {
            hwnd: hwnd.0 as usize,
            style,
            ex_style,
            placement,
            topmost: fit.topmost,
            letterboxed: fit.letterboxed,
            monitor: fit.monitor,
        });
    }
}

/// Fits an already borderless `hwnd` again: after the swap chain changes
/// aspect, the display or its scaling changes, or the window lands on
/// another monitor. On the window's thread.
fn refit_borderless(hwnd: HWND) {
    let ours = WINDOWED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|w| w.hwnd == hwnd.0 as usize);
    // SAFETY: a plain query of our caller's window.
    if !ours || unsafe { IsIconic(hwnd) }.as_bool() {
        return;
    }
    if let Some(fit) = fit_borderless(hwnd) {
        let mut windowed = WINDOWED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(w) = windowed.as_mut().filter(|w| w.hwnd == hwnd.0 as usize) {
            w.topmost = fit.topmost;
            w.letterboxed = fit.letterboxed;
            w.monitor = fit.monitor;
        }
    }
}

/// What [`fit_borderless`] did.
struct Fit {
    topmost: bool,
    letterboxed: bool,
    monitor: isize,
}

/// Sizes the frameless `hwnd` to the swap chain's aspect inside the monitor
/// it is on, with the black backdrop over the rest of the monitor when that
/// leaves bars; `None` if the monitor is not known. On the window's thread.
fn fit_borderless(hwnd: HWND) -> Option<Fit> {
    let _dpi = PerMonitorDpiAwareness::enter();
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
    };
    // SAFETY: our caller's window and our backdrop, on the window's thread.
    unsafe {
        let handle = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        let mut monitor = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if !GetMonitorInfoW(handle, &mut monitor).as_bool() {
            return None;
        }
        let env_on = |name: &str| {
            std::env::var(name)
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
        };
        let composed = env_on("LARP_BORDERLESS_COMPOSED");
        let wine = on_wine();
        let short = Borderless {
            exact: env_on("LARP_BORDERLESS_EXACT"),
            composed,
            wine,
        }
        .stays_short();
        let m = monitor.rcMonitor;
        let mw = m.right - m.left;
        let mh = m.bottom - m.top;
        let packed = SWAPCHAIN_SIZE.load(Ordering::Acquire);
        let (sw, sh) = ((packed >> 32) as u32, packed as u32);
        // Under Wine, winex11 makes a window full-screen only if it covers its
        // whole monitor; a smaller window over a second one is not that.
        let (ox, oy, fit_w, fit_h) = if wine || env_on("LARP_BORDERLESS_STRETCH") {
            (0, 0, mw, mh)
        } else {
            fit_aspect(mw, mh, sw, sh)
        };
        let letterboxed = fit_w < mw || fit_h < mh;
        let borderless_h = if !letterboxed && short {
            fit_h.saturating_sub(1)
        } else {
            fit_h
        };
        // When `borderless_h` is 1 px shorter than the monitor to stay in DWM Composed Flip,
        // or when letterboxed smaller than the monitor over a full-screen black backdrop,
        // Windows Shell leaves the taskbar on top unless promoted to HWND_TOPMOST while active
        // (cleared on WM_ACTIVATE WA_INACTIVE for Alt+Tab).
        let topmost = short || letterboxed;
        // Topmost only while the game is the foreground window: placed from
        // the background (startup after the user switched away, or a settings
        // change), a topmost game and backdrop would cover the app in use and
        // no WA_INACTIVE would come to clear it. WM_ACTIVATE promotes it once
        // the game is activated. HWND_NOTOPMOST is HWND_TOP for a window that
        // is not topmost, and clears it for one a refit no longer wants topmost.
        let foreground = GetForegroundWindow() == hwnd;
        let (z_after, z_flags) = match (foreground, topmost) {
            (false, _) => (None, SWP_NOZORDER),
            (true, true) => (Some(HWND_TOPMOST), SET_WINDOW_POS_FLAGS(0)),
            (true, false) => (Some(HWND_NOTOPMOST), SET_WINDOW_POS_FLAGS(0)),
        };
        let _ = SetWindowPos(
            hwnd,
            z_after,
            m.left + ox,
            m.top + oy,
            fit_w,
            borderless_h,
            SWP_NOOWNERZORDER | SWP_FRAMECHANGED | z_flags,
        );
        if letterboxed {
            // Made inside the Per-Monitor v2 scope above, so it measures
            // the monitor in the same pixels as the game window.
            if let Some(backdrop) = ensure_backdrop() {
                let _ = SetWindowPos(
                    backdrop,
                    Some(hwnd),
                    m.left,
                    m.top,
                    mw,
                    mh,
                    SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOOWNERZORDER,
                );
            }
        } else {
            hide_backdrop();
        }
        tracing::info!(
            left = m.left + ox,
            top = m.top + oy,
            width = fit_w,
            height = borderless_h,
            letterboxed,
            topmost,
            foreground,
            "display mode: borderless fullscreen active"
        );
        Some(Fit {
            topmost,
            letterboxed,
            monitor: handle.0 as isize,
        })
    }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("larp");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("larp"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

/// A prelude copy from a host shadow into a title list's scratch buffer.
type CardFill = (ID3D12Resource, u64, std::sync::Arc<crate::shadow::Shadow>, u64, u64);

enum PreludeWork<T> {
    Sync,
    Fills(Vec<T>),
    TitleBarriers(Vec<crate::barriers::Batch>),
}

/// Keep a lone barrier recording intact. Only look ahead for a merge if
/// there is no open tail or pending work and this fence group continues.
fn can_fold_here(
    has_title_tail: bool,
    has_prelude: bool,
    write_mark: bool,
    next: impl FnOnce() -> Option<(u8, Repeat, bool)>,
) -> bool {
    has_title_tail || has_prelude || (!write_mark && next().is_some_and(|(work, repeat, fills)| {
        work == GPU_BARRIERS || (repeat.again && repeat.syncs) || fills
    }))
}

fn can_append_prelude(unique: bool, write_mark: bool, separate: bool) -> bool {
    unique && !write_mark && !separate
}

fn share_trailing_prelude(has_title_tail: bool, has_prelude: bool, enabled: bool) -> bool {
    enabled && has_prelude && !has_title_tail
}

#[inline(always)]
fn work_after_command(work: u8, preserves_twin: impl FnOnce() -> bool) -> u8 {
    if work == GPU_TWIN_SYNCED && preserves_twin() { GPU_TWIN_SYNCED } else { GPU_COMMANDS }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TwinSync {
    depth: usize,
    colour: usize,
    mips: [u32; 2],
    slices: [u32; 2],
}

impl TwinSync {
    fn for_copy(depth: usize, colour: usize, sub: [u32; 6], shape: [u32; 3], has_plane_pass: bool) -> Option<Self> {
        // Where there is also a depth plane pass, equality of the copied
        // stencil plane says nothing about the depth plane.
        let [mips, slices, planes] = shape;
        if has_plane_pass || mips == 0 || slices == 0 {
            return None;
        }
        let [first_mip, mip_count, first_slice, slice_count, first_plane, plane_count] = sub;
        let (mips, slices) = if sub == crate::barriers::WHOLE {
            ([0, mips], [0, slices])
        } else if planes != 1 {
            return None;
        } else if mip_count == 0 {
            // With NumMipLevels zero, the first field is a flat index.
            let (mip, slice) = (first_mip % mips, first_mip / mips);
            if slice >= slices {
                return None;
            }
            ([mip, mip + 1], [slice, slice + 1])
        } else {
            let end_mip = first_mip.checked_add(mip_count)?;
            let end_slice = first_slice.checked_add(slice_count)?;
            if end_mip > mips || end_slice > slices || slice_count == 0 || first_plane != 0 || plane_count != 1 {
                return None;
            }
            ([first_mip, end_mip], [first_slice, end_slice])
        };
        Some(Self { depth, colour, mips, slices })
    }

    fn covers(self, next: Self) -> bool {
        self.depth == next.depth
            && self.colour == next.colour
            && self.mips[0] <= next.mips[0]
            && next.mips[1] <= self.mips[1]
            && self.slices[0] <= next.slices[0]
            && next.slices[1] <= self.slices[1]
    }

    // A copy makes both sides equal, independent of its direction.
    // Grow that proof only by a single adjacent or overlapping strip.
    // A hole, an L shape or two uncovered ends requires the original copy.
    fn extend(self, next: Self) -> Option<(Self, [u32; 6])> {
        if self.depth != next.depth || self.colour != next.colour {
            return None;
        }
        let mut union = self;
        let mut strip = next;
        let (old, new, span, needed) = if self.mips == next.mips {
            (self.slices, next.slices, &mut union.slices, &mut strip.slices)
        } else if self.slices == next.slices {
            (self.mips, next.mips, &mut union.mips, &mut strip.mips)
        } else {
            return None;
        };
        if old[0] <= new[0] && new[0] <= old[1] && old[1] < new[1] {
            span[1] = new[1];
            needed[0] = old[1];
        } else if new[0] < old[0] && old[0] <= new[1] && new[1] <= old[1] {
            span[0] = new[0];
            needed[1] = old[0];
        } else {
            return None;
        }
        let [m, end_m] = strip.mips;
        let [s, end_s] = strip.slices;
        Some((union, [m, end_m - m, s, end_s - s, 0, 1]))
    }

    fn is_whole(self, [mips, slices, planes]: [u32; 3]) -> bool {
        planes == 1 && self.mips == [0, mips] && self.slices == [0, slices]
    }
}

/// Default-on runtime optimization flag (mirrors Whiskey's `optimization`).
fn opt_flag(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| {
        !matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false")
    })
}

/// `LARP_TWIN_VERSIONING` (default on): multi-pair depth/twin sync tracking
/// and per-resource invalidation so unrelated writes and buffer-only compute
/// dispatches do not force redundant 4K depth/twin copies.
pub(crate) fn twin_versioning() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_TWIN_VERSIONING"))
}

/// Allow a wholly empty padded SRV to use the shared zero buffer.
pub(crate) fn shadow_pad_elide() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_SHADOW_PAD_ELIDE"))
}

/// Tracks up to 8 simultaneously synchronized `(depth, colour)` pairs on a
/// single command list (`LARP_TWIN_VERSIONING`).
#[derive(Default, Debug, Clone)]
struct TwinSyncTracker {
    entries: Vec<TwinSync>,
}

impl TwinSyncTracker {
    const CAP: usize = 8;

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn covers(&self, next: TwinSync) -> bool {
        self.entries.iter().any(|e| e.covers(next))
    }

    fn extend(&self, next: TwinSync) -> Option<(TwinSync, [u32; 6])> {
        self.entries.iter().find_map(|e| e.extend(next))
    }

    fn record(&mut self, entry: TwinSync) {
        if let Some(slot) = self
            .entries
            .iter_mut()
            .find(|e| e.depth == entry.depth && e.colour == entry.colour)
        {
            *slot = entry;
            return;
        }
        if self.entries.len() >= Self::CAP {
            self.entries.remove(0);
        }
        self.entries.push(entry);
    }

    /// Called only while synchronized. The caller clears the tracker when
    /// this returns false, just as it does for an arbitrary GPU command.
    fn retain_after_write(&mut self, dest: usize, versioned: bool) -> bool {
        if !versioned {
            return false;
        }
        self.invalidate_resource(dest);
        !self.is_empty()
    }

    fn invalidate_resource(&mut self, raw: usize) {
        self.entries.retain(|e| e.depth != raw && e.colour != raw);
    }
}

fn plane_range(sub: [u32; 6], [mips, slices, planes]: [u32; 3]) -> Option<[u32; 6]> {
    let stride = mips.checked_mul(slices)?;
    if stride == 0 || planes == 0 {
        return None;
    }
    if sub == crate::barriers::WHOLE {
        return Some([0, mips, 0, slices, 0, planes]);
    }
    if sub[1] == 0 {
        let index = sub[0];
        return (index / stride < planes).then_some([
            index % mips,
            1,
            index % stride / mips,
            1,
            index / stride,
            1,
        ]);
    }
    for (range, end) in sub.chunks_exact(2).zip([mips, slices, planes]) {
        if range[1] == 0 || range[0].checked_add(range[1])? > end {
            return None;
        }
    }
    Some(sub)
}

fn queue_barriers<T>(work: &mut Vec<PreludeWork<T>>, batches: Vec<crate::barriers::Batch>) {
    let mut previous_full = ends_in_full_wait(work);
    let keep = |batch: &crate::barriers::Batch| {
        let full = batch.full();
        !(std::mem::replace(&mut previous_full, full) && full)
    };
    if let Some(PreludeWork::TitleBarriers(queued)) = work.last_mut() {
        queued.extend(batches.into_iter().filter(keep));
    } else {
        let mut batches = batches;
        batches.retain(keep);
        if !batches.is_empty() {
            work.push(PreludeWork::TitleBarriers(batches));
        }
    }
}

fn ends_in_full_wait<T>(work: &[PreludeWork<T>]) -> bool {
    match work.last() {
        Some(PreludeWork::Sync) => true,
        Some(PreludeWork::TitleBarriers(batches)) => batches.last().is_some_and(crate::barriers::Batch::full),
        _ => false,
    }
}

/// Join neighboring copies or consecutive full waits within a group. A
/// full wait between copies stays in that order on the shared list.
fn queue_prelude<T>(work: &mut Vec<PreludeWork<T>>, sync: bool, mut fills: Vec<T>) {
    if sync && !ends_in_full_wait(work) {
        work.push(PreludeWork::Sync);
    }
    if !fills.is_empty() {
        if let Some(PreludeWork::Fills(queued)) = work.last_mut() {
            queued.append(&mut fills);
        } else {
            work.push(PreludeWork::Fills(fills));
        }
    }
}

/// A compare shares the open copy-back list when there is one.
fn new_tail_list_if_needed<T>(has_copybacks: bool, make: impl FnOnce() -> T) -> Option<T> {
    (!has_copybacks).then(make)
}

/// Action for one group boundary in [`Host::send_groups`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GroupAction {
    /// Submit `lists[start..end]` and signal a fresh fence value.
    ExecuteAndSignal(usize, usize),
    /// No lists ran since the previous group boundary: reuse its fence mark.
    ReusePreviousMark,
    /// Leading empty boundary before any list ran: signal the queue as-is.
    SignalEmpty,
}

/// Plans `ExecuteCommandLists` slices and fence signals for `ends`, avoiding
/// redundant `Signal` calls when skipped no-op lists collapse adjacent write
/// boundaries onto the same `lists` index.
fn plan_group_actions(ends: &[usize]) -> impl Iterator<Item = GroupAction> + '_ {
    let mut start = 0;
    ends.iter().enumerate().map(move |(group, &end)| {
        if start != end {
            let action = GroupAction::ExecuteAndSignal(start, end);
            start = end;
            action
        } else if group != 0 {
            GroupAction::ReusePreviousMark
        } else {
            GroupAction::SignalEmpty
        }
    })
}

#[cfg(test)]
mod group_plan_tests {
    use super::*;

    #[test]
    fn barrier_folding_requires_shared_work_in_the_same_fence_group() {
        let commands = || Some((GPU_COMMANDS, Repeat::default(), false));
        let barriers = || Some((GPU_BARRIERS, Repeat::default(), false));
        assert!(!can_fold_here(false, false, false, commands));
        assert!(!can_fold_here(false, false, false, || None));
        assert!(can_fold_here(false, false, false, barriers));
        assert!(can_fold_here(false, true, false, commands));
        assert!(can_fold_here(true, false, true, commands));
        assert!(!can_fold_here(false, false, true, barriers));
        assert!(can_fold_here(false, false, false, || Some((GPU_COMMANDS, Repeat::default(), true))));
        let repeated = Repeat { again: true, syncs: true, worked: false };
        assert!(can_fold_here(false, false, false, || Some((GPU_EMPTY, repeated, false))));
    }

    #[test]
    fn held_lately_retains_two_colliding_copies() {
        let cache: HeldLately = std::array::from_fn(|_| HeldSet::default());
        let a = 0x1000;
        let b = (a + 16..).step_by(16).find(|&p| held_lately_set(p) == held_lately_set(a)).unwrap();
        for copy in [a, b] {
            let set = &cache[held_lately_set(copy)];
            assert!(!set.contains(copy));
            set.remember(copy);
        }
        for copy in [a, b, a, b] {
            assert!(cache[held_lately_set(copy)].contains(copy));
        }
    }

    #[test]
    fn scoped_uav_inputs_deduplicate_by_resource_or_fall_back_as_a_unit() {
        let pieces = [(1, 4), (2, 2), (1, 9), (3, 0), (2, 1)];
        let inputs = scoped_inputs(pieces.into_iter(), |(id, _)| id).unwrap();
        assert_eq!(&inputs[..], &[(1, 4), (2, 2), (3, 0)]);
        assert!(!inputs.spilled());
        assert_eq!(scoped_inputs((0..80).map(|i| i % 8), |id| id).unwrap().len(), 8);
        assert!(scoped_inputs(0..9, |id| id).is_none());
        assert!(scoped_inputs(std::iter::empty(), |id| id).is_none());
    }

    #[test]
    fn fenced_repeated_and_individually_timed_lists_cannot_take_following_maintenance() {
        assert!(can_append_prelude(true, false, false));
        assert!(!can_append_prelude(true, true, false));
        assert!(!can_append_prelude(false, false, false));
        assert!(!can_append_prelude(true, false, true));
    }

    #[test]
    fn a_trailing_prelude_can_take_copybacks_when_no_title_tail_is_open() {
        assert!(share_trailing_prelude(false, true, true));
        assert!(!share_trailing_prelude(true, true, true));
        assert!(!share_trailing_prelude(false, false, true));
        assert!(!share_trailing_prelude(false, true, false));
    }

    #[test]
    fn a_twin_copy_covers_only_contained_subresources_of_the_same_pair() {
        let whole = crate::barriers::WHOLE;
        let shape = [3, 4, 1];
        let region = [1, 2, 1, 2, 0, 1];
        let flat = [5, 0, 0, 0, 0, 0];
        let pair = |sub| TwinSync::for_copy(1, 2, sub, shape, false).unwrap();
        let synced = pair(region);
        assert!(pair([0, 3, 0, 4, 0, 1]).is_whole(shape));
        assert!(!synced.is_whole(shape));
        assert!(!pair(whole).is_whole([3, 4, 2]));
        assert!(pair(whole).covers(synced));
        assert!(synced.covers(pair(flat)));
        assert_eq!(pair(flat), pair([2, 1, 1, 1, 0, 1]));
        assert!(!synced.covers(pair([2, 1, 1, 3, 0, 1])));
        assert!(!synced.covers(pair([0, 1, 1, 1, 0, 1])));
        assert!(!synced.covers(pair(whole)));
        assert!(!synced.covers(TwinSync::for_copy(3, 2, flat, shape, false).unwrap()));
        assert!(!synced.covers(TwinSync::for_copy(1, 3, flat, shape, false).unwrap()));
        assert!(TwinSync::for_copy(1, 2, whole, shape, true).is_none());
        assert!(TwinSync::for_copy(1, 2, flat, [3, 4, 2], false).is_none());
        assert!(TwinSync::for_copy(1, 2, [12, 0, 0, 0, 0, 0], shape, false).is_none());
        assert!(TwinSync::for_copy(1, 2, [0, 1, 0, 1, 1, 1], shape, false).is_none());
        let one = |sub| TwinSync::for_copy(1, 2, sub, [1, 1, 1], false);
        assert_eq!(one(whole), one([0; 6]));
        assert_eq!(one(whole), one([0, 1, 0, 1, 0, 1]));
    }

    #[test]
    fn only_read_only_commands_retain_a_twin_sync() {
        assert_eq!(work_after_command(GPU_TWIN_SYNCED, || true), GPU_TWIN_SYNCED);
        assert_eq!(work_after_command(GPU_TWIN_SYNCED, || false), GPU_COMMANDS);
        for work in [GPU_EMPTY, GPU_BARRIERS, GPU_COMMANDS] {
            assert_eq!(work_after_command(work, || panic!("no synchronized twin")), GPU_COMMANDS);
        }
    }

    #[test]
    fn compare_uses_the_title_or_copy_back_tail_when_present() {
        assert!(new_tail_list_if_needed(true, || panic!("a title or copy-back list is already open")).is_none());
        assert_eq!(new_tail_list_if_needed(false, || "compare"), Some("compare"));
    }

    #[test]
    fn folded_title_barriers_run_after_their_own_fills() {
        use crate::barriers::{Batch, FULL, Global};
        use PreludeWork::{Fills, TitleBarriers};

        let narrower = Global { sync: [0, 0], access: [0, 0] };
        let full = || Batch::new(&[FULL], &[]);
        let mut prelude = Vec::new();
        queue_prelude(&mut prelude, false, vec![1]);
        queue_barriers(&mut prelude, vec![full(), full()]);
        queue_barriers(&mut prelude, vec![Batch::new(&[narrower], &[]), full()]);
        queue_prelude(&mut prelude, true, vec![2]);
        queue_barriers(&mut prelude, vec![full()]);
        assert!(matches!(
            prelude.as_slice(),
            [Fills(first), TitleBarriers(global), Fills(second), TitleBarriers(tail)]
                if first == &[1] && second == &[2]
                    && global.iter().map(Batch::full).eq([true, false, true])
                    && tail.iter().map(Batch::full).eq([true])
        ));
    }

    #[test]
    fn folded_global_wait_shares_a_repeated_wait_only_when_adjacent() {
        use crate::barriers::{Batch, FULL};
        use PreludeWork::{Fills, Sync, TitleBarriers};

        let mut prelude = Vec::new();
        queue_prelude(&mut prelude, true, vec![]);
        queue_barriers(&mut prelude, vec![Batch::new(&[FULL], &[])]);
        queue_prelude(&mut prelude, false, vec![1]);
        queue_barriers(&mut prelude, vec![Batch::new(&[FULL], &[])]);
        assert!(matches!(prelude.as_slice(), [Sync, Fills(fills), TitleBarriers(batches)]
            if fills == &[1] && batches.len() == 1 && batches[0].full()));
    }

    #[test]
    fn adjacent_preludes_preserve_wait_order() {
        use PreludeWork::{Fills, Sync};

        let mut prelude = Vec::new();
        queue_prelude(&mut prelude, true, vec![]);
        queue_prelude(&mut prelude, true, vec![1]);
        queue_prelude(&mut prelude, false, vec![2, 3]);
        queue_prelude(&mut prelude, true, vec![4]);
        assert!(matches!(prelude.as_slice(), [Sync, Fills(a), Sync, Fills(b)] if a == &[1, 2, 3] && b == &[4]));
    }

    #[test]
    fn skipped_noop_lists_collapse_duplicate_write_marks_and_preserve_leading_signal() {
        // Two write-ending lists separated by skipped no-op lists collapse to one signal.
        assert_eq!(
            plan_group_actions(&[2, 2, 5, 5]).collect::<Vec<_>>(),
            vec![
                GroupAction::ExecuteAndSignal(0, 2),
                GroupAction::ReusePreviousMark,
                GroupAction::ExecuteAndSignal(2, 5),
                GroupAction::ReusePreviousMark,
            ]
        );
        // Leading write on an empty list still signals once; a second empty one reuses it.
        assert_eq!(
            plan_group_actions(&[0, 0, 3]).collect::<Vec<_>>(),
            vec![
                GroupAction::SignalEmpty,
                GroupAction::ReusePreviousMark,
                GroupAction::ExecuteAndSignal(0, 3),
            ]
        );
        assert!(plan_group_actions(&[]).next().is_none());
    }
}

/// Whether two sets of buffer identity keys (`dirty` shadow addresses vs `copies`
/// `(src, dst)` shadow address pairs) are completely disjoint, allowing both to
/// share one graphics command list without breaking D3D12 implicit `COMMON` decay.
fn shadow_sets_disjoint(dirty: &[usize], copy_pairs: &[(usize, usize)]) -> bool {
    if dirty.is_empty() || copy_pairs.is_empty() {
        return true;
    }
    if dirty.len() <= 16 {
        copy_pairs.iter().all(|&(src, dst)| !dirty.contains(&src) && !dirty.contains(&dst))
    } else {
        let set: FastSet<usize> = dirty.iter().copied().collect();
        copy_pairs.iter().all(|&(src, dst)| !set.contains(&src) && !set.contains(&dst))
    }
}

#[cfg(test)]
mod target_views_and_card_before_tests {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    use super::{
        RTV_CACHE_SLOTS, RTV_PIN_WINDOW, ViewSlotCache, dsv_desc_key, rtv_desc_key, shadow_sets_disjoint,
    };

    #[test]
    fn retirement_only_invalidates_target_capable_resources() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let epoch = AtomicU64::new(1);
        let retire = |dimension, flags| {
            let desc = D3D12_RESOURCE_DESC { Dimension: dimension, Flags: flags, ..Default::default() };
            super::invalidate_retired_target(&desc, &epoch);
            epoch.load(Ordering::Acquire)
        };
        assert_eq!(retire(D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE), 1);
        // Ray-tracing acceleration structures use UAV buffers.
        assert_eq!(retire(D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), 1);
        assert_eq!(retire(D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE), 1);
        assert_eq!(retire(D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), 1);
        assert_eq!(retire(D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), 2);
        assert_eq!(retire(D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL), 3);
        assert_eq!(retire(D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), 4);
    }

    #[test]
    fn raw_targets_are_invalidated_before_reaper_startup_or_fallback() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;

        for worker_started in [false, true] {
            let epoch = AtomicU64::new(0);
            let mut queued = Vec::new();
            let resources = [
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ]
            .into_iter()
            .enumerate()
            .map(|(i, flags)| {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    Flags: flags,
                    ..Default::default()
                };
                (i, desc)
            });
            let handoff = |items| {
                assert_eq!(epoch.load(Ordering::Acquire), 2);
                if worker_started {
                    queued = items;
                }
                // A failed start drops the whole batch without iterating it.
            };
            super::retire_raw(resources, &epoch, |i, _| i, Some(handoff));
            assert_eq!(queued.len(), if worker_started { 4 } else { 0 });
            assert_eq!(epoch.load(Ordering::Acquire), 2);
        }
    }

    #[test]
    fn view_slot_cache_hits_and_reuses_slots() {
        let mut cache: ViewSlotCache<u32, 8, 4> = ViewSlotCache::new();
        let (s1, hit1) = cache.lookup_or_alloc(10);
        assert!(!hit1);
        let (s2, hit2) = cache.lookup_or_alloc(20);
        assert!(!hit2);
        assert_ne!(s1, s2);

        let (s1_again, hit1_again) = cache.lookup_or_alloc(10);
        assert!(hit1_again);
        assert_eq!(s1_again, s1);
    }

    #[test]
    fn view_slot_cache_never_evicts_recently_hit_slot_within_same_draw_batch() {
        let mut cache: ViewSlotCache<u32, RTV_CACHE_SLOTS, RTV_PIN_WINDOW> = ViewSlotCache::new();
        for k in 0..RTV_CACHE_SLOTS as u32 {
            let (slot, hit) = cache.lookup_or_alloc(k);
            assert!(!hit);
            assert_eq!(slot, k as usize);
        }
        let mut batch_slots = Vec::new();
        let (s0, hit0) = cache.lookup_or_alloc(0);
        assert!(hit0);
        assert_eq!(s0, 0);
        batch_slots.push(s0);
        for extra in 1000..1007u32 {
            let (s, hit) = cache.lookup_or_alloc(extra);
            assert!(!hit);
            assert!(!batch_slots.contains(&s), "batch slot {s} collided with earlier MRT handle {batch_slots:?}");
            batch_slots.push(s);
        }
    }

    #[test]
    fn view_slot_cache_epoch_clear_preserves_recent_slot_pins() {
        let mut cache: ViewSlotCache<u32, RTV_CACHE_SLOTS, RTV_PIN_WINDOW> = ViewSlotCache::new();
        let mut batch_slots = Vec::new();
        for i in 0..8u32 {
            cache.clear();
            let (s, hit) = cache.lookup_or_alloc(i);
            assert!(!hit);
            assert!(!batch_slots.contains(&s), "mid-draw epoch clear overwrote earlier MRT slot {s}");
            batch_slots.push(s);
        }
    }

    #[test]
    fn rtv_and_dsv_desc_keys_ignore_union_tail_bytes_and_distinguish_fields() {
        let mut rtv_a = D3D12_RENDER_TARGET_VIEW_DESC {
            Format: DXGI_FORMAT(28),
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let mut rtv_b = rtv_a;
        rtv_b.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV {
            MipSlice: 1,
            FirstArraySlice: 99,
            ArraySize: 77,
            PlaneSlice: 0,
        };
        rtv_a.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: 1, PlaneSlice: 0 };
        rtv_b.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: 1, PlaneSlice: 0 };
        assert_eq!(rtv_desc_key(&rtv_a), rtv_desc_key(&rtv_b));

        rtv_b.Anonymous.Texture2D.MipSlice = 2;
        assert_ne!(rtv_desc_key(&rtv_a), rtv_desc_key(&rtv_b));

        let mut dsv_a = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT(40),
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            Flags: D3D12_DSV_FLAG_NONE,
            ..Default::default()
        };
        let mut dsv_b = dsv_a;
        dsv_b.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_DSV {
            MipSlice: 0,
            FirstArraySlice: 55,
            ArraySize: 12,
        };
        dsv_a.Anonymous.Texture2D = D3D12_TEX2D_DSV { MipSlice: 0 };
        dsv_b.Anonymous.Texture2D = D3D12_TEX2D_DSV { MipSlice: 0 };
        assert_eq!(dsv_desc_key(&dsv_a), dsv_desc_key(&dsv_b));

        dsv_b.Flags = D3D12_DSV_FLAG_READ_ONLY_DEPTH;
        assert_ne!(dsv_desc_key(&dsv_a), dsv_desc_key(&dsv_b));
    }

    #[test]
    fn shadow_sets_disjoint_detects_overlap_on_src_or_dst() {
        assert!(shadow_sets_disjoint(&[], &[(1, 2)]));
        assert!(shadow_sets_disjoint(&[1, 2], &[]));
        assert!(shadow_sets_disjoint(&[1, 2, 3], &[(4, 5), (6, 7)]));
        assert!(!shadow_sets_disjoint(&[1, 2, 3], &[(4, 2)]));
        assert!(!shadow_sets_disjoint(&[1, 2, 3], &[(3, 9)]));

        let large_dirty: Vec<usize> = (1..=32).collect();
        assert!(shadow_sets_disjoint(&large_dirty, &[(100, 200), (300, 400)]));
        assert!(!shadow_sets_disjoint(&large_dirty, &[(100, 200), (17, 400)]));
    }
}

#[cfg(test)]
mod lazy_touch_and_submit_tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn completed_leases_detach_once_and_leave_in_flight_entries() {
        let mut pool = [(1, Some(11)), (3, Some(33)), (2, Some(22)), (0, None)];
        assert_eq!(completed_leases(pool.iter_mut().map(|(n, l)| (*n, l)), 2), [11, 22]);
        assert!(completed_leases(pool.iter_mut().map(|(n, l)| (*n, l)), 2).is_empty());
        assert_eq!(pool[1].1, Some(33));
        assert_eq!(completed_leases(pool.iter_mut().map(|(n, l)| (*n, l)), 3), [33]);
    }

    #[test]
    fn repeated_list_waits_before_its_first_cpu_fill() {
        let steps = [Step::Fill(80, 12, 8, StepFrom::FillTable)];
        let mut copies = SubmitCopies::default();
        copies.written.push((16, 24));
        copies.gather(1, &steps);
        copies.gather(3, &steps);
        let mut plan = FastMap::default();
        for step in &copies.items {
            plan_cpu_fill(&mut plan, step);
        }
        // Both occurrences bypass the initial settle, so the shared wait
        // must cover the overlapping bytes before list 1 reads them.
        assert_eq!(blocked_by_steps(&copies.written, &[], &copies.items, &plan), None);
        assert_eq!(plan.len(), 1);
        assert!(matches!(plan.get(&copies.items[0].at), Some(Planned::Wait(1, 12, 20))));
    }

    #[test]
    fn gathered_steps_match_recorded_order_and_blocking_across_repeated_lists() {
        let first = [
            Step::Host(Box::new(|| {})),
            Step::Copy(40, 10, 4, StepFrom::CopyRegion),
            Step::Fill(80, 12, 8, StepFrom::FillTable),
        ];
        let second = [Step::HostRead(42, 8, Box::new(|| {})), Step::Copy(20, 50, 2, StepFrom::CopyResource)];
        let run = [Step::Run(Box::new(|| {}))];
        let lists = [&first[..], &second[..], &first[..], &run[..]];
        let mut copies = SubmitCopies::default();
        for with_run in [false, true] {
            let lists = &lists[..if with_run { 4 } else { 3 }];
            copies.written.push((0, 64));
            for (i, steps) in lists.iter().enumerate() {
                copies.gather(i, steps);
            }
            let expected: Vec<_> = lists.iter().enumerate().flat_map(|(list, steps)| {
                steps.iter().enumerate().filter_map(move |(i, step)| {
                    (!matches!(step, Step::Host(_))).then_some((list, i, step as *const Step as usize))
                })
            }).collect();
            assert_eq!(copies.items.iter().map(|t| (t.list, t.step_idx, t.at)).collect::<Vec<_>>(), expected);
            assert_eq!(copies.has_run, with_run);

            for mask in 0..8 {
                let mut planned = FastMap::default();
                for (i, step) in [&first[1], &first[2], &second[1]].into_iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        planned.insert(step as *const Step as usize, Planned::Wait(0, 0, 1));
                    }
                }
                for address in 0..64 {
                    let written = [(address, address + 1)];
                    // Reference: walk the original lists directly, taking the
                    // first conflicting read unless a later Run overrides it.
                    let mut expected = None;
                    for step in lists.iter().flat_map(|steps| steps.iter()) {
                        let hit = |a: usize, len: usize| (a..a + len).contains(&address);
                        let on_card = planned.contains_key(&(step as *const Step as usize));
                        match *step {
                            Step::Run(_) => expected = Some((WHY_RUN, None)),
                            Step::Copy(dst, src, len, _) if !on_card && (hit(dst, len) || hit(src, len)) => {
                                expected.get_or_insert((WHY_READ, Some(15)));
                            }
                            Step::Fill(_, src, len, _) if !on_card && hit(src, len) => {
                                expected.get_or_insert((WHY_READ, Some(16)));
                            }
                            Step::HostRead(src, len, _) if hit(src, len) => {
                                expected.get_or_insert((WHY_READ, Some(16)));
                            }
                            _ => {}
                        }
                    }
                    assert_eq!(blocked_by_steps(&written, &[], &copies.items, &planned), expected);
                }
            }
            copies.reset();
            assert!(copies.items.is_empty() && !copies.has_run);
        }
    }

    #[test]
    fn exact_reads_remain_blocking_when_an_aliased_refresh_is_planned() {
        let refresh = CardStep {
            list: 0, step_idx: 0, at: 1, kind: CardKind::Refresh, from: 24, to: 32, src: 0, shadow_ptr: 7,
        };
        let exact = CardStep { step_idx: 1, at: 2, kind: CardKind::Read, ..refresh };
        let mut plan = FastMap::default();
        let check = |steps: &[CardStep], owner, plan: &FastMap<_, _>| {
            blocked_by_steps(&[(16, 32)], &[(owner, 16, 32)], steps, plan)
        };
        assert_eq!(check(&[refresh, exact], 7, &plan), None);
        assert_eq!(check(&[refresh], 8, &plan), Some((WHY_READ, Some(17))));
        plan.insert(1, Planned::Refresh(Vec::new()));
        assert_eq!(check(&[refresh], 8, &plan), None);
        assert_eq!(check(&[refresh, exact], 8, &plan), Some((WHY_READ, Some(17))));
        assert_eq!(check(&[exact], 0, &plan), Some((WHY_READ, Some(17))));
    }

    #[test]
    fn touch_ranges_match_sorting_all_ranges_and_release_bridged_storage() {
        let choices = [(0, 5), (5, 8), (1, 2), (3, 3), (8, 13), (16, 20), (0, 20), (usize::MAX - 1, usize::MAX)];
        for mut code in 0..choices.len().pow(4) {
            let input: [_; 4] = std::array::from_fn(|_| {
                let range = choices[code % choices.len()];
                code /= choices.len();
                range
            });
            let mut ranges = TouchRanges::One(input[0]);
            for &range in &input[1..] {
                ranges.push(range);
            }
            ranges.join();
            let expected = crate::shadow::joined(input.to_vec());
            assert_eq!(&*ranges, expected.as_slice(), "{input:?}");
            assert_eq!(matches!(ranges, TouchRanges::One(_)), expected.len() == 1);
        }
    }

    #[test]
    fn sorted_range_walk_matches_probing_each_interval() {
        let ranges = [(0, 4), (4, 5), (2, 2), (7, 9), (9, 12), (6, 22), (21, 26), (usize::MAX - 1, usize::MAX)];
        let sets: Vec<_> = (0..1usize << ranges.len())
            .map(|mask| {
                let mut selected = Vec::new();
                for (i, &range) in ranges.iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        selected.push(range);
                    }
                }
                crate::shadow::joined(selected)
            })
            .collect();
        for a in &sets {
            for b in &sets {
                let expected = b.iter().any(|&(from, to)| touches(a, from, to));
                assert_eq!(ranges_meet(a, b), expected, "{a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn range_conflicts_preserve_other_cross_queue_flags() {
        let mut a = Touch::default();
        let mut b = Touch::default();
        a.writes.insert(1, TouchRanges::One((0, 8)));
        b.reads.insert(1, TouchRanges::One((8, 16)));
        assert!(!meet(&a, &b).order);

        b.steps.insert(1, TouchRanges::One((7, 9)));
        let shared = meet(&a, &b);
        assert!(shared.order && !shared.ranges);

        b.writes.insert(2, TouchRanges::One((30, 50)));
        a.reads.insert(2, TouchRanges::Many(vec![(0, 20), (49, 70)]));
        a.held.insert(2);
        a.textures.insert(3, TexUse { write: false, bracket: false });
        b.textures.insert(3, TexUse { write: true, bracket: false });
        for shared in [meet(&a, &b), meet(&b, &a)] {
            assert!(shared.order && shared.ranges && shared.held && shared.textures);
        }
    }

    #[test]
    fn dirty_masks_keep_every_field_until_the_recording_is_cleared() {
        let dirty = std::sync::atomic::AtomicU16::new(0);
        for (a, b) in [(DIRTY_NAMED, DIRTY_ENTRIES), (DIRTY_CARD_READS, DIRTY_CARD_CONSTANTS)] {
            for first in [a, b] {
                mark_fields(&dirty, DIRTY_SCRATCH);
                mark_fields(&dirty, first);
                mark_fields(&dirty, a | b);
                mark_fields(&dirty, a | b);
                // HostList::clear takes this mask after the last flight lands.
                assert_eq!(dirty.swap(0, Ordering::Relaxed), DIRTY_SCRATCH | a | b);
            }
        }
    }

    #[test]
    fn meet_orders_cross_queue_rt_writes_without_serializing_non_rt_work() {
        let none = Touch::default();
        let read = Touch { rt_read: true, ..Touch::default() };
        let write = Touch { rt_write: true, ..Touch::default() };
        let both = Touch { rt_read: true, rt_write: true, ..Touch::default() };

        // RT write meets RT read or RT write in either direction.
        assert!(meet(&write, &read).order);
        assert!(meet(&read, &write).order);
        assert!(meet(&write, &write).order);
        assert!(meet(&both, &read).order);
        assert!(meet(&read, &both).order);

        // Concurrent RT reads and non-RT compute still overlap freely.
        assert!(!meet(&read, &read).order);
        assert!(!meet(&write, &none).order);
        assert!(!meet(&none, &write).order);
        assert!(!meet(&read, &none).order);
        assert!(!meet(&none, &none).order);
    }

    fn linear_push_declared(out: &mut Vec<(usize, Vec<(usize, usize)>)>, key: usize, range: (usize, usize)) {
        match out.iter_mut().find(|(k, _)| *k == key) {
            Some((_, ranges)) => {
                if !ranges.contains(&range) {
                    ranges.push(range);
                }
            }
            None => out.push((key, vec![range])),
        }
    }

    #[test]
    fn declared_writes_dedup_matches_linear_reference() {
        let fixed = [
            (0x100usize, (0usize, 64usize)),
            (0x200, (128, 256)),
            (0x100, (0, 64)),
            (0x100, (0, 128)),
            (0x300, (64, 96)),
            (0x200, (128, 256)),
            (0x200, (512, 640)),
            (0x100, (256, 512)),
        ];
        let mut fast: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let mut by_key: FastMap<usize, usize> = FastMap::default();
        let mut linear: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for &(key, range) in &fixed {
            push_declared_range(&mut fast, &mut by_key, key, || key, range);
            linear_push_declared(&mut linear, key, range);
        }
        assert_eq!(fast, linear);

        let mut seed: u64 = 0x5EED_CAFE_BABE_1234;
        let mut next = || -> usize {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let mut fast_fuzz: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let mut by_key_fuzz: FastMap<usize, usize> = FastMap::default();
        let mut linear_fuzz: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for _ in 0..300 {
            let key = 0x1000 + (next() % 17) * 8;
            let addr = (next() % 12) * 64;
            let len = ((next() % 4) + 1) * 64;
            let range = (addr, addr + len);
            push_declared_range(&mut fast_fuzz, &mut by_key_fuzz, key, || key, range);
            linear_push_declared(&mut linear_fuzz, key, range);
        }
        assert_eq!(fast_fuzz, linear_fuzz);
    }

    #[test]
    fn flight_touch_pending_materializes_lazily_and_caches() {
        let touch = FlightTouch::Pending {
            noted: PreludeNotes { moves: vec![11, 22], read: vec![33, 44] },
            from: 42,
            built: std::sync::OnceLock::new(),
        };
        match &touch {
            FlightTouch::Pending { built, .. } => assert!(built.get().is_none()),
            FlightTouch::Ready(_) => panic!("expected Pending"),
        }
        let calls = AtomicUsize::new(0);
        let first = touch.get_or_build(|noted, from| {
            calls.fetch_add(1, Ordering::Relaxed);
            Touch::of(&[], None, noted, from)
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(first.from, 42);
        assert!(first.textures.get(&11).is_some_and(|u| u.bracket && !u.write));
        assert!(first.textures.get(&22).is_some_and(|u| u.bracket && !u.write));
        assert!(first.fills.contains(&33));
        assert!(first.fills.contains(&44));

        let second = touch.get_or_build(|_, _| panic!("builder must not run twice"));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(std::ptr::eq(first, second));
    }

    #[test]
    fn flight_touch_ready_returns_without_invoking_builder() {
        let touch = FlightTouch::Ready(Box::new(Touch { from: 99, ..Touch::default() }));
        let got = touch.get_or_build(|_, _| panic!("Ready touch must not invoke builder"));
        assert_eq!(got.from, 99);
    }

    #[test]
    fn clone_step_shadow_returns_none_for_out_of_bounds() {
        assert!(clone_step_shadow(&[], 0, 0).is_none());
    }
}

#[cfg(test)]
pub(crate) mod wait_test_support;

#[cfg(test)]
mod in_air_seqlock_tests {
    use super::{flights_write, in_air_changed, in_air_disjoint};
    use std::sync::Mutex;

    /// Serializes tests that mutate the global `IN_AIR` state.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn seqlock_bounds_match_written_ranges_and_clear_to_disjoint() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        in_air_changed(&[], &[]);
        assert!(in_air_disjoint(0x1000, 0x2000));
        assert!(!flights_write(0x1000, 0x2000));

        in_air_changed(&[(0x2000, 0x3000), (0x5000, 0x6000)], &[(1, 0x2000, 0x3000)]);
        // Strictly outside [0x2000, 0x6000) -> lock-free disjoint fast path.
        assert!(in_air_disjoint(0x1000, 0x2000));
        assert!(in_air_disjoint(0x6000, 0x7000));
        assert!(!flights_write(0x1000, 0x2000));
        assert!(!flights_write(0x6000, 0x7000));

        // Inside gap [0x3000, 0x5000) -> falls through to RwLock and returns false.
        assert!(!in_air_disjoint(0x3000, 0x5000));
        assert!(!flights_write(0x3000, 0x5000));

        // Overlapping ranges -> returns true.
        assert!(!in_air_disjoint(0x2800, 0x2900));
        assert!(flights_write(0x2800, 0x2900));
        assert!(flights_write(0x5F00, 0x6100));

        // Clearing restores empty fast path.
        in_air_changed(&[], &[]);
        assert!(in_air_disjoint(0x2800, 0x2900));
        assert!(!flights_write(0x2800, 0x2900));
    }

    #[test]
    fn seqlock_handles_concurrent_readers_and_writer() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        in_air_changed(&[], &[]);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        // Far-below range must never falsely report written.
                        assert!(!flights_write(0x100, 0x200));
                        // Overlap query may race with writer, must never panic or hang.
                        let _ = flights_write(0x4000, 0x4100);
                    }
                })
            })
            .collect();
        for i in 0..2000usize {
            if i % 2 == 0 {
                in_air_changed(&[(0x4000, 0x5000)], &[(99, 0x4000, 0x5000)]);
            } else {
                in_air_changed(&[], &[]);
            }
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for r in readers {
            r.join().expect("reader thread panicked");
        }
        in_air_changed(&[], &[]);
    }
}

#[cfg(test)]
mod prelude_sends_tests {
    use super::prepend_batch;

    #[test]
    fn prepend_batch_preserves_order_and_shifts_group_ends() {
        let mut prefix = vec!["obj", "mip"];
        let mut target = vec!["title0", "title1", "title2", "copyback"];
        let mut ends = vec![2, 4];

        prepend_batch(&mut prefix, &mut target, &mut ends);

        assert!(prefix.is_empty());
        assert_eq!(target, ["obj", "mip", "title0", "title1", "title2", "copyback"]);
        assert_eq!(ends, [4, 6]);
    }

    #[test]
    fn prepend_batch_noop_when_prefix_empty() {
        let mut prefix: Vec<&str> = Vec::new();
        let mut target = vec!["title0", "title1"];
        let mut ends = vec![1];

        prepend_batch(&mut prefix, &mut target, &mut ends);

        assert!(prefix.is_empty());
        assert_eq!(target, ["title0", "title1"]);
        assert_eq!(ends, [1]);
    }

    #[test]
    fn prepend_batch_handles_empty_target_lists() {
        let mut prefix = vec!["obj"];
        let mut target: Vec<&str> = Vec::new();
        let mut ends: Vec<usize> = Vec::new();

        prepend_batch(&mut prefix, &mut target, &mut ends);

        assert!(prefix.is_empty());
        assert_eq!(target, ["obj"]);
        assert!(ends.is_empty());
    }
}

#[cfg(test)]
mod borderless_tests {
    use super::{
        ASKED_BORDERLESS, ASKED_WINDOWED, Borderless, PerMonitorDpiAwareness, fit_aspect,
        startup_borderless,
    };

    #[cfg(windows)]
    #[test]
    fn dxgi_recovery_queries_once_per_event_and_requires_exclusive_mode() {
        use super::{AtomicBool, Ordering, exclusive_after_event};
        let pending = AtomicBool::new(false);
        for state in [None, Some(false), Some(true)] {
            assert!(!exclusive_after_event(&pending, || panic!("unexpected DXGI query")));
            pending.store(true, Ordering::Relaxed);
            assert_eq!(exclusive_after_event(&pending, || state), state == Some(true));
            assert!(!pending.load(Ordering::Relaxed));
        }
    }

    #[test]
    fn fit_aspect_letterboxes_and_pillarboxes_cleanly() {
        assert_eq!(fit_aspect(2560, 1600, 2560, 1440), (0, 80, 2560, 1440));
        assert_eq!(fit_aspect(2560, 1600, 3840, 2160), (0, 80, 2560, 1440));
        assert_eq!(fit_aspect(3440, 1440, 2560, 1440), (440, 0, 2560, 1440));
        assert_eq!(fit_aspect(2560, 1440, 2560, 1440), (0, 0, 2560, 1440));
        assert_eq!(fit_aspect(2560, 1600, 0, 0), (0, 0, 2560, 1600));
        // 4:3 on 16:9, and 16:9 on a portrait monitor.
        assert_eq!(fit_aspect(1920, 1080, 1024, 768), (240, 0, 1440, 1080));
        assert_eq!(fit_aspect(1080, 1920, 1920, 1080), (0, 656, 1080, 608));
    }

    #[test]
    fn fit_aspect_drops_slivers_of_one_percent_or_less() {
        // 16:9 on 1360x768 would leave a 3 px bar; on 1366x768 it fits.
        assert_eq!(fit_aspect(1360, 768, 1920, 1080), (0, 0, 1360, 768));
        assert_eq!(fit_aspect(1366, 768, 1920, 1080), (0, 0, 1366, 768));
        // 16:10 on 16:9 (10% bars) is still pillarboxed.
        assert_eq!(fit_aspect(1920, 1080, 1680, 1050), (96, 0, 1728, 1080));
    }

    #[test]
    fn windows_keeps_a_pixel_off_only_for_composed_flip() {
        assert!(Borderless { exact: false, composed: true, wine: false }.stays_short());
        assert!(!Borderless { exact: false, composed: false, wine: false }.stays_short());
        assert!(!Borderless { exact: true, composed: true, wine: false }.stays_short());
    }

    #[test]
    fn wine_covers_its_monitor_exactly() {
        assert!(!Borderless { exact: false, composed: true, wine: true }.stays_short());
        assert!(!Borderless { exact: false, composed: false, wine: true }.stays_short());
        assert!(!Borderless { exact: true, composed: true, wine: true }.stays_short());
    }

    #[test]
    fn startup_display_mode_defaults_to_borderless_and_respects_windowed() {
        assert!(startup_borderless(0, None));
        assert!(startup_borderless(0, Some("")));
        assert!(startup_borderless(0, Some("borderless")));
        assert!(startup_borderless(0, Some("fullscreen")));
        assert!(!startup_borderless(0, Some("windowed")));
        assert!(!startup_borderless(0, Some("0")));
        assert!(!startup_borderless(ASKED_WINDOWED, Some("borderless")));
        assert!(startup_borderless(ASKED_BORDERLESS, Some("windowed")));
    }

    #[test]
    fn per_monitor_dpi_scope_restores_the_thread_context() {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn GetThreadDpiAwarenessContext() -> isize;
            fn AreDpiAwarenessContextsEqual(first: isize, second: isize) -> i32;
        }
        // SAFETY: only inspects the current test thread's DPI awareness context.
        unsafe {
            let before = GetThreadDpiAwarenessContext();
            {
                let _scope = PerMonitorDpiAwareness::enter();
                let current = GetThreadDpiAwarenessContext();
                assert_ne!(current, 0);
                assert_ne!(AreDpiAwarenessContextsEqual(current, -4), 0);
            }
            let after = GetThreadDpiAwarenessContext();
            assert_ne!(AreDpiAwarenessContextsEqual(before, after), 0);
        }
    }
}

/// Deduplicates upload buffers by key and sums each unique buffer's width
/// once (larpcity/larp#5399).
fn dedup_buffers_by_key<T>(
    buffers: impl IntoIterator<Item = T>,
    mut key_of: impl FnMut(&T) -> usize,
    mut bytes_of: impl FnMut(&T) -> usize,
) -> (Vec<T>, usize) {
    let mut seen = FastSet::default();
    let mut unique = Vec::new();
    let mut total_bytes = 0usize;
    for buffer in buffers {
        if seen.insert(key_of(&buffer)) {
            total_bytes = total_bytes.saturating_add(bytes_of(&buffer));
            unique.push(buffer);
        }
    }
    (unique, total_bytes)
}

/// Retires each distinct upload `ID3D12Resource` once, by raw COM pointer:
/// uploads share arena buffers, and retiring the same buffer twice would
/// count its `GetDesc().Width` twice for the reaper budget and drop it
/// twice. The reaper (`renderopt::reap`) measures every resource it takes, so
/// one retirement each counts each unique buffer's width once. `retire`
/// itself is unchanged (larpcity/larp#5399).
fn retire_unique_upload_buffers(buffers: impl IntoIterator<Item = ID3D12Resource>) {
    let (unique, _bytes) = dedup_buffers_by_key(
        buffers,
        |b| b.as_raw() as usize,
        |b| {
            // SAFETY: live D3D12 buffer resource.
            usize::try_from(unsafe { b.GetDesc() }.Width).unwrap_or(usize::MAX)
        },
    );
    for buffer in unique {
        retire(buffer);
    }
}

#[cfg(test)]
mod mip_texture_tests {
    use super::{FastMap, MIP_SCAN, mip_texture_slot};

    #[test]
    fn mip_slots_survive_failed_resolutions_and_index_growth() {
        let mut seen = Vec::new();
        let mut index = FastMap::default();
        let key = |i: usize| (i + 3) * 64;
        let key_of = |value: &usize| *value;
        for i in 0..=2 * MIP_SCAN {
            let k = key(i);
            let failed = mip_texture_slot(&mut seen, &mut index, k, key_of, || None);
            assert_eq!(failed, None);
            assert_eq!(seen.len(), i);
            assert!(!index.contains_key(&k));
            if i <= MIP_SCAN {
                assert_eq!(index.capacity(), 0);
            }
            let slot = mip_texture_slot(&mut seen, &mut index, k, key_of, || Some(k));
            assert_eq!(slot, Some(i));
            if i >= MIP_SCAN {
                assert_eq!(index.len(), i + 1);
            }
            for j in 0..=i {
                let duplicate = || panic!("resolved twice");
                let slot = mip_texture_slot(&mut seen, &mut index, key(j), key_of, duplicate);
                assert_eq!(slot, Some(j));
            }
        }
    }
}

#[cfg(test)]
mod mips_retire_batch_tests {
    use super::dedup_buffers_by_key;

    #[test]
    fn deduplicates_upload_buffers_and_counts_unique_bytes_once() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Buf {
            ptr: usize,
            bytes: usize,
        }

        let arena_a = Buf { ptr: 0x1000, bytes: 32 << 20 };
        let own_b = Buf { ptr: 0x2000, bytes: 12 << 20 };
        let arena_c = Buf { ptr: 0x3000, bytes: 32 << 20 };

        let input = [arena_a, arena_a, own_b, arena_a, arena_c, own_b];
        let (unique, total_bytes) = dedup_buffers_by_key(input, |b| b.ptr, |b| b.bytes);

        assert_eq!(unique, vec![arena_a, own_b, arena_c]);
        assert_eq!(total_bytes, (32 + 12 + 32) << 20);

        let (empty, empty_bytes) = dedup_buffers_by_key(Vec::<Buf>::new(), |b| b.ptr, |b| b.bytes);
        assert!(empty.is_empty());
        assert_eq!(empty_bytes, 0);
    }
}

#[cfg(test)]
mod removal_report_tests {
    use super::*;

    #[test]
    fn breadcrumb_ops_and_allocations_are_named() {
        assert_eq!(op_text(D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH), "op 42 DispatchMesh");
        assert_eq!(op_text(D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER), "op 15 ResourceBarrier");
        assert_eq!(op_text(D3D12_AUTO_BREADCRUMB_OP(1000)), "op 1000 video or other");
        assert_eq!(allocation_kind(D3D12_DRED_ALLOCATION_TYPE_RESOURCE), "resource");
        assert_eq!(allocation_kind(D3D12_DRED_ALLOCATION_TYPE(30)), "type 30");
    }

    #[test]
    fn work_in_flight_is_bounded_by_enhanced_barriers_too() {
        let op = D3D12_AUTO_BREADCRUMB_OP;
        // dispatch, Barrier, marker, mesh, marker, mesh, Barrier, dispatch
        let history = [op(6), op(45), op(0), op(42), op(0), op(42), op(45), op(6)];
        let markers = [(2, "first".to_owned()), (4, "second".to_owned())];
        let text = in_flight(&history, &markers, 5);
        assert!(text.starts_with(", commands 2..6 between its barriers:"), "{text}");
        assert!(text.contains("; command 3 (op 42 DispatchMesh): first"), "{text}");
        assert!(text.contains("; command 5 (op 42 DispatchMesh): second"), "{text}");
        assert!(!text.contains("command 7"), "{text}");
    }

    #[test]
    fn deferred_gpu_write_ranges_preserve_gaps_and_reset() {
        let mut deferred = Deferred::default();
        for (address, len) in [(40, 8), (12, 4), (8, 4), (10, 2), (24, 0), (32, 12)] {
            deferred.note_gpu_write(address, len);
        }
        assert_eq!(deferred.gpu_writes, [(8, 16), (32, 48)]);
        assert!(!touches(&deferred.gpu_writes, 16, 32));
        assert!(!touches(&deferred.gpu_writes, 12, 12));
        assert!(touches(&deferred.gpu_writes, 15, 32));
        assert!(touches(&deferred.gpu_writes, 16, 33));
        deferred.note_gpu_write(14, 20);
        deferred.note_gpu_write(usize::MAX - 8, 16);
        assert_eq!(deferred.gpu_writes, [(8, 48), (usize::MAX - 8, usize::MAX)]);
        deferred.clear();
        assert!(deferred.gpu_writes.is_empty());
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an isolated D3D12 device and buffer registry"]
    fn deferred_gpu_write_tracks_only_this_recording() {
        let list = host().expect("D3D12 host").new_list().unwrap();
        let bytes = [0u8; 512];
        let base = bytes.as_ptr() as usize;
        crate::shadow::register(1, base as u64, bytes.len() as u64);
        let shadow = crate::shadow::find(base as u64, 64).unwrap();
        list.bump_indirect_epoch();
        assert!(!list.has_dirty(DIRTY_GPU_WRITES));
        assert!(!list.defers_gpu_write(base, 64));
        shadow.gpu_writes(&list, base as u64 + 16, 16);
        assert!(list.has_dirty(DIRTY_GPU_WRITES));
        assert!(list.defers_gpu_write(base + 15, 2));
        assert!(list.defers_gpu_write(base + 31, 2));
        assert!(!list.defers_gpu_write(base, 16));
        assert!(!list.defers_gpu_write(base + 32, 16));
        list.close();
        list.reset();
        assert!(!list.has_dirty(DIRTY_GPU_WRITES));
        assert!(!list.defers_gpu_write(base, 64));
        list.defer_gpu_write(&shadow, base + 48, 8);
        assert!(!list.defers_gpu_write(base + 16, 16));
        assert!(list.defers_gpu_write(base + 48, 8));
        list.close();
        list.release();
        crate::shadow::unregister(1, base as u64);
    }

    #[test]
    fn vkd3d_fault_wait_secs_defaults_to_45_and_honors_override() {
        assert_eq!(parse_fault_wait_secs(None), 45);
        assert_eq!(parse_fault_wait_secs(Some("")), 45);
        assert_eq!(parse_fault_wait_secs(Some("invalid")), 45);
        assert_eq!(parse_fault_wait_secs(Some("0")), 0);
        assert_eq!(parse_fault_wait_secs(Some(" 40 ")), 40);
        assert_eq!(parse_fault_wait_secs(Some("999")), 120);
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an isolated D3D12 device"]
    fn note_rt_write_marks_gpu_work_and_prevents_barrier_folding() {
        let device = host().expect("D3D12 host");
        let list = device.new_list().unwrap();
        assert!(!list.has_gpu_work());
        list.note_barriers(&[crate::barriers::FULL], &[]);
        assert_eq!(list.gpu_work.load(Ordering::Relaxed), GPU_BARRIERS);
        assert!(list.fold_barriers(true, false, || true).is_some());

        list.note_rt_write();
        assert!(list.has_gpu_work());
        assert_eq!(list.gpu_work.load(Ordering::Relaxed), GPU_COMMANDS);
        assert!(list.fold_barriers(true, false, || true).is_none());
        assert!(!list.has_pending_barriers.load(Ordering::Relaxed));
        list.close();
        list.release();
    }
    #[cfg(windows)]
    #[test]
    #[ignore = "requires an isolated D3D12 device and registered upload object"]
    fn private_constant_and_padded_srv_copies_preserve_twin_sync() {
        let device = host().expect("D3D12 host");
        crate::shadow::first_upload_tests::with_object(|bytes| {
            let address = bytes.as_ptr() as u64;
            let shadow = crate::shadow::find(address, 4).unwrap();
            let list = device.new_list().unwrap();
            let pair = TwinSync::for_copy(1, 2, crate::barriers::WHOLE, [1, 1, 1], false).unwrap();
            list.mark_dirty(DIRTY_SYNCED_TWIN);
            list.synced_twin.lock().unwrap().record(pair);
            list.gpu_work.store(GPU_TWIN_SYNCED, Ordering::Relaxed);

            list.card_constants_at(&shadow, address, 4).unwrap();
            assert_eq!(list.gpu_work.load(Ordering::Relaxed), GPU_TWIN_SYNCED);
            assert!(list.synced_twin.lock().unwrap().covers(pair));
            list.card_srv_padded(&shadow, address, 4, 16).unwrap();
            assert_eq!(list.gpu_work.load(Ordering::Relaxed), GPU_TWIN_SYNCED);
            assert!(list.synced_twin.lock().unwrap().covers(pair));

            list.note_gpu_work();
            assert_eq!(list.gpu_work.load(Ordering::Relaxed), GPU_COMMANDS);
            assert!(list.synced_twin.lock().unwrap().is_empty());
            list.close();
            list.release();
        });
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an isolated D3D12 device and registered upload object"]
    fn padded_reread_after_declared_gpu_write_allocates_a_new_snapshot() {
        let device = host().expect("D3D12 host");
        crate::shadow::first_upload_tests::with_object(|bytes| {
            let address = bytes.as_ptr() as u64;
            let shadow = crate::shadow::find(address, 4).unwrap();
            assert!(!shadow.owned());
            let list = device.new_list().unwrap();
            let first = list.card_srv_padded(&shadow, address, 4, 16).unwrap();
            shadow.gpu_writes(&list, address, 4);
            list.bump_indirect_epoch();
            let second = list.card_srv_padded(&shadow, address, 4, 16).unwrap();
            assert_ne!(first, second);
            assert_eq!(list.card_reads.lock().unwrap().len(), 2);
            list.close();
            list.release();
            assert!(list.card_constants.lock().unwrap().slabs.is_empty());
        });
    }

    #[test]
    fn card_constants_pool_caps_spare_vram_and_releases_on_reset() {
        let empty = CardConstants::default();
        assert!(empty.slabs.is_empty());
        assert_eq!(empty.used, 0);
        assert!(!empty.readable);
        assert_eq!(CARD_CONST_FIRST, 256 << 10);
        assert_eq!(CARD_CONST_FULL, 1 << 20);
        assert!(CARD_CONST_SPARE_MOST <= 48 << 20);
        assert_eq!(CARD_CONST_SPARE_MOST, 32 << 20);
        assert!(SPARE_MOST <= 96 << 20);

        let mut pool: CardConstPool<u32> = CardConstPool::new();
        assert_eq!(pool.bytes, 0);
        assert_eq!(pool.take(CARD_CONST_FIRST), None);

        // Return 2x 256 KiB and 1x 1 MiB slabs; LIFO reuse per size class.
        let mut returned = vec![(1, CARD_CONST_FIRST), (2, CARD_CONST_FIRST), (3, CARD_CONST_FULL)];
        pool.give(&mut returned);
        assert!(returned.is_empty(), "slabs within cap must be admitted");
        assert_eq!(pool.bytes, 2 * CARD_CONST_FIRST + CARD_CONST_FULL);
        assert_eq!(pool.take(CARD_CONST_FIRST), Some(2));
        assert_eq!(pool.take(CARD_CONST_FULL), Some(3));
        assert_eq!(pool.bytes, CARD_CONST_FIRST);

        // Flood pool beyond CARD_CONST_SPARE_MOST (32 MiB): excess slabs must remain in `returned`
        // so the caller releases their VRAM outside the lock.
        let mut flood: Vec<(u32, u64)> = (10..60).map(|id| (id, CARD_CONST_FULL)).collect();
        pool.give(&mut flood);
        assert!(pool.bytes <= CARD_CONST_SPARE_MOST);
        assert_eq!(pool.bytes, 31 * CARD_CONST_FULL + CARD_CONST_FIRST);
        assert_eq!(flood.len(), 50 - 31, "excess slabs above 32 MiB cap must be rejected for release");
        // Verify all remaining 1 MiB slabs drain cleanly back to 256 KiB.
        let mut popped = 0u64;
        while pool.take(CARD_CONST_FULL).is_some() {
            popped += 1;
        }
        assert_eq!(popped, 31);
        assert_eq!(pool.bytes, CARD_CONST_FIRST);
        assert_eq!(pool.take(CARD_CONST_FIRST), Some(1));
        assert_eq!(pool.bytes, 0);

        // Odd/invalid slab sizes are never hoarded.
        let mut odd = vec![(99, 128 << 10)];
        pool.give(&mut odd);
        assert_eq!(odd, vec![(99, 128 << 10)]);
        assert_eq!(pool.bytes, 0);
    }

    #[test]
    fn private_card_copies_preserve_but_cannot_restore_twin_sync() {
        let pair = TwinSync::for_copy(1, 2, crate::barriers::WHOLE, [1, 1, 1], false).unwrap();
        let mut tracker = TwinSyncTracker::default();
        tracker.record(pair);

        // A constant copy followed by a padded SRV copy targets only bind slabs.
        let constants = work_after_command(GPU_TWIN_SYNCED, || true);
        let padded = work_after_command(constants, || true);
        assert_eq!(padded, GPU_TWIN_SYNCED);
        assert!(tracker.covers(pair));

        // A write to the twin invalidates the proof even if more slab copies follow.
        let written = work_after_command(padded, || tracker.retain_after_write(pair.colour, true));
        assert_eq!(work_after_command(written, || true), GPU_COMMANDS);
        assert!(!tracker.covers(pair));
    }

    #[test]
    fn twin_copies_a_b_a_only_copy_the_first_two_pairs() {
        let pair = |d, c| TwinSync::for_copy(d, c, crate::barriers::WHOLE, [1, 1, 1], false).unwrap();
        let (a, b) = (pair(1, 2), pair(3, 4));
        let mut tracker = TwinSyncTracker::default();
        let mut work = GPU_EMPTY;
        let mut copies = Vec::new();
        for next in [a, b, a] {
            if work == GPU_TWIN_SYNCED && tracker.covers(next) {
                continue;
            }
            if work_after_command(work, || tracker.retain_after_write(next.colour, true)) != GPU_TWIN_SYNCED {
                tracker.clear();
            }
            copies.push(next);
            tracker.record(next);
            work = GPU_TWIN_SYNCED;
        }
        assert_eq!(copies, [a, b]);
        assert!(tracker.retain_after_write(a.depth, true));
        assert!(!tracker.covers(a));
        assert!(tracker.covers(b));
        assert!(!tracker.retain_after_write(a.depth, false));
    }

    #[test]
    fn twin_sync_tracker_preserves_unrelated_pairs_and_extends_strips() {
        let shape = [2, 4, 1];
        let a_part = TwinSync::for_copy(10, 20, [0, 2, 0, 2, 0, 1], shape, false).unwrap();
        let a_more = TwinSync::for_copy(10, 20, [0, 2, 1, 2, 0, 1], shape, false).unwrap();
        let b_whole = TwinSync::for_copy(30, 40, crate::barriers::WHOLE, shape, false).unwrap();
        let mut tracker = TwinSyncTracker::default();
        tracker.record(a_part);
        tracker.record(b_whole);
        assert!(tracker.covers(a_part));
        assert!(tracker.covers(b_whole));
        // Extending pair A leaves pair B untouched and only requests uncovered slice 2.
        let (union, strip) = tracker.extend(a_more).expect("adjacent slice strip extends");
        assert_eq!(strip, [0, 2, 2, 1, 0, 1]);
        tracker.record(union);
        assert!(tracker.covers(a_more));
        assert!(tracker.covers(b_whole));
        // Invalidating an unrelated color RT (99) preserves both pairs; invalidating depth 10 drops only pair A.
        tracker.invalidate_resource(99);
        assert!(tracker.covers(a_more));
        assert!(tracker.covers(b_whole));
        tracker.invalidate_resource(10);
        assert!(!tracker.covers(a_more));
        assert!(tracker.covers(b_whole));
    }

    #[test]
    fn plane_pass_decodes_flat_stencil_and_partial_mips() {
        let shape = [4, 3, 2];
        assert_eq!(plane_range([18, 0, 0, 0, 0, 0], shape), Some([2, 1, 1, 1, 1, 1]));
        let partial = [1, 2, 2, 1, 0, 2];
        assert_eq!(plane_range(partial, shape), Some(partial));
        assert_eq!(plane_range(crate::barriers::WHOLE, shape), Some([0, 4, 0, 3, 0, 2]));
        assert_eq!(plane_range([3, 2, 0, 1, 0, 1], shape), None);
    }
}
