//! Host ray-tracing structures, the only ones the title's structures are made as.
//!
//! The title builds its structures through `XboxBvhBuilder.dll` ([`crate::bvh`] hooks the
//! calls). The DLL's prebuild, build, rehydrate and copy are not called: the prebuild is
//! answered with the host device's, and each other call is recorded on the host list of the
//! title's list as host D3D12 work in its place:
//!
//! - **prebuild** ([`prebuild`]): the host's sizes of the same inputs, translated as the build
//!   translates them ([`header`], [`describe`]: levels, counts, formats, flags, which buffers
//!   are present; no buffer is read, as D3D12's prebuild reads none). Every size the title has
//!   for a structure and its scratch comes from this call, so its arena, budget and caps count
//!   the host's bytes. Inputs the layer does not build by their description (procedural, a
//!   format or layout it does not take) are answered 0, the title's own word for no
//!   structure: it allocates and builds nothing for them;
//! - **build**: a bottom level from the call's geometry descriptions (vertex and index
//!   buffers from their host copies, each geometry's 3x4 transform as the title's bytes at the
//!   call ([`Job::transforms`]); the console's packed index format 53, as 16-bit indices, and
//!   its quantised vertex format 16 decoded by passes of ours first), a top level from its
//!   instance descriptions with every prebuilt bottom level's title address replaced by its
//!   host structure's (a pass of ours; an instance naming no host structure gets mask 0 and no
//!   structure, and is counted). An update needs the structure it updates; without one it is
//!   a full build, counted. Its scratch is the range of the title's scratch buffer the call
//!   names ([`title_scratch`]);
//! - **rehydrate**: a full build from the call's geometry descriptions (the build does not
//!   read the dehydrated bytes; diagnostics builds count their leaves' opaque bits), with
//!   scratch of the layer's own (the title gives a rehydrate none);
//! - **copy**: a clone of the source's host structure, or a compaction of it (below).
//!
//! **The title's structure memory is the layer's buffers.** Every block of it the title asks
//! for (`xmem_alloc_wc_256_or_break`: its arena's block, each top level's, the cube's and the
//! quad's) is a host buffer in the structures' state (reserved, below), and the title is
//! given its card address ([`block`]); the title's own allocator hands out ranges of the
//! arena's block as offsets from that address. So a structure the title allocates is named
//! by its card address: a build's or a copy's destination is used as it is, inside the block
//! it lies in, and an update is in place. A build or copy is refused, and counted, when the host's size is
//! larger than the range the title gave it (the arena's size entry for a range it handed out,
//! the block's size for a block) or when the address is in no such range ([`range_at`]). The
//! title's free (`xmem_free_bvh`, [`freed`]) of an arena range ends the layer's record of the
//! structure there and lets the arena have it back; of a block, releases the buffer once the
//! submissions in flight have run, and every record in it ends. The title's order (the fills
//! it waits before a free, its barriers) keeps a range from being written while a list that
//! reads what was there may run, as on the console.
//!
//! **Prebuilt structures** (a rehydrate's: the console builder's output inside a drawable's
//! streamed resource) are the one kind named by a title address, an address of streamed
//! memory. Each lies in a range on 256 bytes of a buffer of the layer's that several share
//! ([`Slab`], [`Lease`]); a rehydrate at a mapped address builds into the same range when it
//! is large enough, else into a new one. One ends when the streamed memory its address lies
//! in is taken back ([`released`]), as on the console, where it is bytes of that memory; its
//! range is free again once no top level built while it was alive can name it ([`Lease`]).
//! No buffer of the layer's that holds structures has a card range that meets streamed
//! memory's address range ([`structure_buffer`]), so a name is one kind or the other.
//!
//! The layer's record of a structure ([`Structure`], [`MAP`], by its name) says what it built
//! there: its level and flags (an update and a compaction need them), where the card writes
//! its compacted size, its copy of positions, and the buffer it lies in (held by the lists that
//! use it). Lifetime: a buffer is released only when the title frees it (a block) or its last
//! range goes (a slab), and no top level built from it and no list that used it (until that
//! list is reset) holds it. A top level holds the buffers its bottom levels lie in ([`Holds`]):
//! the arena's block and the slabs.
//!
//! Translated programs that query a structure view (`larp_shader::emit::sites`) are bound
//! the host top level of the view's address ([`structure`]), or an empty top level of ours
//! when none was built there.
//!
//! The title's compacted-size asks are answered from the host structure's own post-build
//! information (emitted into a layer buffer at the build, copied into the title's destination
//! on the same list, which the layer puts back into title memory after the submission), and a
//! compaction copy compacts the host structure to the size in that layer buffer. On NVIDIA
//! under Wine, updatable structures report their full size and are cloned instead. Without host
//! ray tracing ([`ready`]: no hooks, or a device below tier 1.1) the calls make nothing, the
//! prebuild is the console library's own and the title's memory functions run as they were
//! ([`crate::bvh`]).
//!
//! Each host bottom level also has a copy of its triangles' positions in one pool buffer
//! ([`Range`]), written by a pass of ours ([`TRIANGLES`]) from the inputs its build reads, and
//! each host top level an array of one dword an instance: the pool offset of the copy of the
//! bottom level the instance names, or [`NONE`]. A replacement shader that declares them
//! (`shader_replace`, `positions` in its `.views`) reads both through root UAVs
//! ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
//!
//! **Memory where it is used.** The blocks of the title's structure memory and the positions'
//! pool are named by addresses that must not change, and are used in a small part of their
//! size: each is a reserved buffer whose memory is mapped chunk by chunk where it is used
//! (`crate::sparse`), made whole where that cannot be. What names bytes of one holds the span
//! of those bytes for as long as it does, so a chunk is not unmapped under it: a structure's
//! record ([`Structure`]), the top levels built over it ([`Holds`]), every list that builds into
//! it, copies from or into it, or binds a top level (the list's holds, until its reset), and a
//! view-heap slot that shows a top level ([`Shown`]); a range of the pool, which its holders
//! hold ([`Range`]). A list recorded before a fill's builds and run behind them traces
//! structures it holds no span of ([`structure`] binds the record of the build before): such a
//! list is of the frame of that fill, and the title gives a structure's memory back two fills
//! after its last request at the earliest,
//! so by then it has been submitted, and an unmapping goes behind everything
//! submitted. A chunk mapped again holds anything: every taker writes its bytes before anything
//! reads them (a build, a structure copy, the passes that write a copy of positions or an
//! instance array).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

use crate::askwhy::{Ask, Who};
use crate::host::{HostList, host, transition};
use crate::sparse::{Class, Span, Sparse};

/// The pool's size, `LARP_RT_POSITIONS_MB` (MiB, 1 to 4095: a pool offset is a dword),
/// default [`POOL_MB`]. The triangles alive are not known before a run counts them; the report
/// says the pool's most used.
fn pool_bytes() -> u64 {
    if off() {
        return 1 << 20;
    }
    let mb = std::env::var("LARP_RT_POSITIONS_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| (1..4096).contains(&mb))
        .unwrap_or(POOL_MB);
    mb << 20
}

/// [`pool_bytes`] by default. Not measured: the triangles alive (a copy is 36 bytes a
/// triangle). Host structures were 144.1 MB in one run and 229.4 MB in another.
const POOL_MB: u64 = 512;

/// The pool's chunk where it is a reserved buffer ([`Sparse`]): its ranges are taken first fit
/// ([`Runs`]), so what is in use lies low, and a chunk of several tiles is mapped in one go.
const POOL_CHUNK: u64 = 1 << 20;

/// A chunk of a block of the title's structure memory where it is a reserved buffer: one tile
/// (where the title's allocators put a structure in a block was not read).
const BLOCK_CHUNK: u64 = 64 << 10;

/// The root UAV `u<SLOT_POOL> space1` of a replacement that declares positions: the pool
/// ([`Range`]), read only.
pub(crate) const SLOT_POOL: u8 = 254;
/// The root UAV `u<SLOT_INSTANCES + k> space1`: the instance array of the top level bound at
/// `t<SLOT_RTAS + k>` (in the pool, read only), beside the structure view `k`.
pub(crate) const SLOT_INSTANCES: u8 = larp_shader::emit::sites::SLOT_RTAS;

/// The structure view whose instance array root UAV `slot` is.
pub(crate) fn instances_view(slot: u8) -> Option<usize> {
    let k = slot.checked_sub(SLOT_INSTANCES)?;
    (k < larp_shader::emit::sites::RTAS_VIEWS).then_some(usize::from(k))
}

/// Whether root UAV `slot` is one of the positions' ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
pub(crate) fn is_positions_slot(slot: u8) -> bool {
    slot == SLOT_POOL || instances_view(slot).is_some()
}

/// An instance array's dword for an instance whose bottom level has no copy.
const NONE: u32 = u32::MAX;

/// What the host side needs, made once: the device's ray-tracing interface, our passes,
/// the empty top level and the counters' buffer.
struct Ready {
    device: ID3D12Device5,
    rt_host: RtHost,
    decode: Pass,
    positions: Pass,
    /// The empty top level (built and run before anything could bind it),
    /// and its cached GPU virtual address.
    empty: ID3D12Resource,
    empty_gpu: u64,
    /// The sites' counters (`larp_shader::emit::sites::RT_COUNTS` dwords), then the
    /// instance misses: written by shaders, read here, plus its cached GPU address.
    counts: ID3D12Resource,
    counts_gpu: u64,
    #[cfg(feature = "diagnostics")]
    counts_data: usize,
    copies: Copies,
}

/// The positions' pool and passes.
struct Copies {
    /// The pool, held for the process's life (the passes and binds use `gpu`): a reserved
    /// buffer mapped where its ranges lie ([`Range`]), or one made whole.
    _pool: ID3D12Resource,
    gpu: u64,
    /// Our pass that writes a bottom level's copy ([`TRIANGLES`]).
    triangles: Pass,
    /// Our pass that copies a range of the pool to another ([`COPY`]).
    copy: Pass,
    /// [`INSTANCES`], which also writes the instance array.
    instances: Pass,
}

// SAFETY: D3D12 objects are free-threaded; `counts_data` is a persistent mapping only read.
unsafe impl Send for Ready {}
// SAFETY: as above.
unsafe impl Sync for Ready {}

static READY: OnceLock<Option<Ready>> = OnceLock::new();

/// `LARP_RT=off` keeps the DXR bindings valid with an empty TLAS.
fn off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let value = std::env::var("LARP_RT").unwrap_or_default();
        match value.trim().to_ascii_lowercase().as_str() {
            "off" => {
                tracing::info!("host ray tracing: LARP_RT=off, rays trace against an empty TLAS");
                true
            }
            "" | "hardware" => false,
            value => {
                tracing::warn!(value, "host ray tracing: invalid LARP_RT, using hardware");
                false
            }
        }
    })
}

/// Minimum aligned size for the title's bookkeeping while BVH builds are off.
const OFF_SIZE: u64 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;
static OFF_SLOTS: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());

/// [`Ready`], made at the first ask (from a builder hook, the prebuild's or the structure
/// memory's detour: no lock of the layer is held there, and making it runs a list of ours);
/// `None` without the builder's hooks or below ray-tracing tier 1.1.
fn ready() -> Option<&'static Ready> {
    if !crate::bvh::hooked() {
        return None;
    }
    READY
        .get_or_init(|| {
            let r = make_ready();
            if r.is_none() {
                tracing::warn!(
                    "host ray tracing: off, the title's build, rehydrate and copy calls make no structures, and the \
                     dispatches of the programs translated with host queries are dropped"
                );
            }
            r
        })
        .as_ref()
}

/// [`Ready`] if it is made, without making it.
fn made() -> Option<&'static Ready> {
    READY.get().and_then(Option::as_ref)
}

fn make_ready() -> Option<Ready> {
    let _zone = larp_tracy::zone!("ray tracing: set-up");
    let host = host()?;
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    let tier = if asked.is_ok() { options.RaytracingTier.0 } else { 0 };
    TIER.store(tier as u64, Ordering::Relaxed);
    tracing::info!(tier = format_args!("{}.{}", tier / 10, tier % 10), "host ray tracing: the device's ray-tracing tier");
    if tier < D3D12_RAYTRACING_TIER_1_1.0 {
        tracing::warn!("host ray tracing: needs tier 1.1 (inline ray queries, the tier-1.1 vertex formats)");
        return None;
    }
    let device = host.device.cast::<ID3D12Device5>().ok()?;
    let decode = pass(&host.device, "packed indices", DECODE, &DECODE_ROOT)?;
    let positions = pass(&host.device, "quantised positions", POSITIONS, &POSITIONS_ROOT)?;
    let size = pool_bytes();
    let Some(copies) = make_copies(&host.device, size) else {
        tracing::warn!(
            mb = size >> 20,
            "host ray tracing: the positions' pool or passes could not be made (its size: LARP_RT_POSITIONS_MB)"
        );
        return None;
    };
    if !off() {
        tracing::info!(mb = size >> 20, "host ray tracing: on, the triangles' positions are copied into a pool");
    }
    let dwords = COUNTS_DWORDS;
    let (counts, data) = host.shared_buffer(crate::hostmem::Pool::RayTracing, u64::from(dwords) * 4)?;
    crate::host::name(&counts, || "host ray tracing counts".into());
    // SAFETY: the mapping of a buffer of that many bytes.
    unsafe { std::ptr::write_bytes(data, 0, dwords as usize * 4) };
    let empty = make_empty(host, &device)?;
    // SAFETY: live buffers owned by `Ready` for the process lifetime.
    let empty_gpu = unsafe { empty.GetGPUVirtualAddress() };
    let counts_gpu = unsafe { counts.GetGPUVirtualAddress() };
    Some(Ready {
        device,
        rt_host: RtHost { wine: crate::host::on_wine(), nvidia: larp_shader::emit::host_nvidia() },
        decode,
        positions,
        empty,
        empty_gpu,
        counts,
        counts_gpu,
        #[cfg(feature = "diagnostics")]
        counts_data: data as usize,
        copies,
    })
}

/// The pool (in unordered access for good: it is written on some lists and read on others,
/// on both queues, and no list knows at its recording what state another left it in; a buffer
/// is promoted to it from the common state at its first use in a list) and its passes. The
/// pool is a reserved buffer ([`Sparse`], chunks of [`POOL_CHUNK`]): a run uses what its
/// triangles need of it, and its offsets stay where they are. Where one cannot be made it is
/// made whole.
fn make_copies(device: &ID3D12Device, size: u64) -> Option<Copies> {
    let triangles = pass(device, "triangle positions", TRIANGLES, &TRIANGLES_ROOT)?;
    let copy = pass(device, "copies of positions", COPY, &COPY_ROOT)?;
    let instances = pass(device, "instances with their copies", INSTANCES, &INSTANCES_ROOT)?;
    const WHAT: &str = "ray tracing positions' pool";
    let sparse = if off() {
        None
    } else {
        Sparse::new(size, POOL_CHUNK, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, Class::Positions)
    };
    let pool = match &sparse {
        Some(s) => {
            crate::host::note_buffer(WHAT, s.resource(), size);
            s.resource().clone()
        }
        None => {
            crate::sparse::whole(Class::Positions);
            buffer(size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, WHAT)?
        }
    };
    crate::host::name(&pool, || "host ray tracing: the positions' pool".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { pool.GetGPUVirtualAddress() };
    *ranges() = Some(Pool::new(size, sparse));
    Some(Copies { _pool: pool, gpu, triangles, copy, instances })
}

/// The first dwords of the counts buffer: the sites' counters, the instance misses, then the
/// samples of the committed hits (`larp_shader::emit::sites::SAMPLES_AT`).
const COUNT_DWORDS: u32 = larp_shader::emit::sites::SAMPLES_AT + larp_shader::emit::sites::SAMPLES;

/// The counts buffer has [`POSITION_COUNTS`] dwords from here: what a
/// replacement that reads positions counts (`shaders/replace/README.md`, "Ray tracing"): per
/// block b (0 to 3) at 3b lanes at the block's position test, lanes with positions, normals of
/// length 0; at 12 lanes at the facing test, lanes passing it. The replacement writes them at
/// byte 4 x this (34000), which its sources state (`RT_COUNTS_AT`); the dwords between
/// [`COUNT_DWORDS`] and it are unused.
pub(crate) const POSITION_COUNTS_AT: u32 = 34000 / 4;
const POSITION_COUNTS: u32 = 16;
const _: () = assert!(COUNT_DWORDS <= POSITION_COUNTS_AT);

/// Dwords of the counts buffer.
const COUNTS_DWORDS: u32 = POSITION_COUNTS_AT + POSITION_COUNTS;

// ---- the pool ----

/// A range of the pool: a bottom level's copy of its triangles' positions, or a top level's
/// instance array. Its bytes go back to the pool when the last holder lets it go: the host
/// structure it belongs to, the top levels built while it was alive, and each list that wrote
/// or bound it (until that list is reset), as for a structure's buffer. Those are every list
/// that names its bytes (a pass that writes it, a copy from or into it, a bind of the top level
/// whose array it is or whose instances' copies it holds), so the range holds the span of its
/// bytes in a reserved pool ([`Span`]): they are mapped while it lives. A pass writes a copy or
/// an array before anything reads it, so a chunk mapped anew holds nothing that is read.
///
/// A copy: dword 0 the geometries G, dwords 1 to G the first triangle of each geometry, dword
/// G + 1 the triangles; from byte 4 (G + 2) 36 bytes a triangle, its three vertices' float3 in
/// the order of its indices, after the geometry's Transform3x4 (the bottom level's space). An
/// array: one dword an instance, in the top level's instance order: the pool offset of the
/// copy of the bottom level the instance names, or [`NONE`].
pub(crate) struct Range {
    at: u64,
    len: u64,
    /// A copy's triangles; 0 for an array.
    triangles: u64,
    array: bool,
    /// Its bytes' memory in a reserved pool ([`allocate`]); `None` in a whole one.
    span: Option<Span>,
}

impl Drop for Range {
    fn drop(&mut self) {
        if let Some(p) = ranges().as_mut() {
            p.give(self);
        }
    }
}

/// Free runs of a range of bytes, taken first fit: offset to length, none touching another. The
/// positions' pool ([`Pool`]) and each buffer of the prebuilt structures ([`Slab`]) are one.
struct Runs(BTreeMap<u64, u64>);

impl Runs {
    /// `len` bytes, all free.
    fn new(len: u64) -> Runs {
        Runs(BTreeMap::from([(0, len)]))
    }

    /// The first free run of `len` bytes.
    fn take(&mut self, len: u64) -> Option<u64> {
        let (&at, &free) = self.0.iter().find(|e| *e.1 >= len)?;
        self.0.remove(&at);
        if free > len {
            self.0.insert(at + len, free - len);
        }
        Some(at)
    }

    /// `len` bytes at `at` free again, joined with the free runs beside them.
    fn give(&mut self, at: u64, len: u64) {
        let (mut from, mut n) = (at, len);
        if let Some((&before, &l)) = self.0.range(..at).next_back()
            && before + l == at
        {
            self.0.remove(&before);
            from = before;
            n += l;
        }
        if let Some(l) = self.0.remove(&(at + len)) {
            n += l;
        }
        self.0.insert(from, n);
    }
}

/// The pool's ranges: free ones by offset, and what is in use (for the report).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct Pool {
    size: u64,
    /// The pool's buffer where it is reserved.
    sparse: Option<Arc<Sparse>>,
    free: Runs,
    used: u64,
    most: u64,
    copies: u64,
    copy_bytes: u64,
    triangles: u64,
    arrays: u64,
    array_bytes: u64,
}

impl Pool {
    fn new(size: u64, sparse: Option<Arc<Sparse>>) -> Pool {
        Pool {
            size,
            sparse,
            free: Runs::new(size),
            used: 0,
            most: 0,
            copies: 0,
            copy_bytes: 0,
            triangles: 0,
            arrays: 0,
            array_bytes: 0,
        }
    }

    /// The first free range of `len` bytes (a multiple of 16).
    fn take(&mut self, len: u64, triangles: u64, array: bool) -> Option<Range> {
        let at = self.free.take(len)?;
        self.used += len;
        self.most = self.most.max(self.used);
        if array {
            self.arrays += 1;
            self.array_bytes += len;
        } else {
            self.copies += 1;
            self.copy_bytes += len;
            self.triangles += triangles;
        }
        Some(Range { at, len, triangles, array, span: None })
    }

    /// `r`'s bytes free again, joined with the free ranges beside them.
    fn give(&mut self, r: &Range) {
        self.free.give(r.at, r.len);
        self.used -= r.len;
        if r.array {
            self.arrays -= 1;
            self.array_bytes -= r.len;
        } else {
            self.copies -= 1;
            self.copy_bytes -= r.len;
            self.triangles -= r.triangles;
        }
    }
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// The pool's ranges (taken inside [`map`]'s lock where both are held, never the reverse; the
/// reserved pool's lock, `crate::sparse`, is taken after this one, never before).
fn ranges() -> std::sync::MutexGuard<'static, Option<Pool>> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A range of `len` bytes (on 16), or `None` when the pool has no room. In a reserved pool the
/// range takes the span of its bytes now (memory for its chunks that have none): where no heap
/// memory can be had it is refused as with no room.
fn allocate(len: u64, triangles: u64, array: bool) -> Option<Arc<Range>> {
    let len = len.max(16).next_multiple_of(16);
    let (taken, sparse) = {
        let mut p = ranges();
        let p = p.as_mut()?;
        (p.take(len, triangles, array), p.sparse.clone())
    };
    // (a range refused here drops, outside the pool's lock, and gives its bytes back)
    let r = taken.and_then(|mut r| {
        if let Some(s) = &sparse {
            r.span = Some(s.span(r.at, r.len)?);
        }
        Some(Arc::new(r))
    });
    if r.is_none() {
        POS[if array { X_ARRAYS_REFUSED } else { X_REFUSED }].fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// The triangles of a geometry as the host builds it (D3D12's primitive indices run below it).
fn triangles_of(d: &D3D12_RAYTRACING_GEOMETRY_DESC) -> u32 {
    // SAFETY: triangle descriptions (`geometry` makes only those).
    let t = unsafe { d.Anonymous.Triangles };
    if t.VertexCount == 0 || t.VertexBuffer.StartAddress == 0 {
        0
    } else if t.IndexFormat == DXGI_FORMAT_UNKNOWN {
        t.VertexCount / 3
    } else {
        t.IndexCount / 3
    }
}

/// The bytes of a copy of `geometries`, with their triangles.
fn copy_len(geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> (u64, u64) {
    let triangles: u64 = geometries.iter().map(|g| u64::from(triangles_of(g))).sum();
    (4 * (geometries.len() as u64 + 2) + 36 * triangles, triangles)
}

/// Positions' counts ([`POS`]): copies written (and of them in their own range again), their
/// triangles, copies refused (no room), copies of a copy, instance arrays written, arrays
/// refused (no room: the top level gets no host structure), and (diagnostics builds, counted
/// on the CPU from the instance descriptions the call read) instances whose bottom level has a
/// copy and instances whose bottom level has a host structure without one.
const X_WRITTEN: usize = 0;
const X_IN_PLACE: usize = 1;
const X_TRIANGLES: usize = 2;
const X_REFUSED: usize = 3;
const X_COPIED: usize = 4;
const X_ARRAYS: usize = 5;
const X_ARRAYS_REFUSED: usize = 6;
#[cfg(feature = "diagnostics")]
const X_WITH: usize = 7;
#[cfg(feature = "diagnostics")]
const X_WITHOUT: usize = 8;
/// Instance arrays made anew at another place for a top level that had one ([`instance_array`]).
const X_ARRAYS_MOVED: usize = 9;
static POS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The empty top level, built on a list of ours and run now.
fn make_empty(host: &'static crate::host::Host, device: &ID3D12Device5) -> Option<ID3D12Resource> {
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        ..Default::default()
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: plain inputs, no descriptions.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    let structure = buffer(
        info.ResultDataMaxSizeInBytes,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        "ray tracing structure",
    )?;
    let scratch =
        buffer(info.ScratchDataSizeInBytes.max(256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "ray tracing scratch")?;
    crate::host::name(&structure, || "host ray tracing: the empty top level".into());
    let list = host.new_list().ok()?;
    let l4 = list.list.cast::<ID3D12GraphicsCommandList4>().ok()?;
    // SAFETY: an open list of ours and live buffers.
    unsafe {
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: structure.GetGPUVirtualAddress(),
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
        };
        l4.BuildRaytracingAccelerationStructure(&desc, None);
    }
    list.note_gpu_work();
    list.keep(&scratch);
    list.close();
    host.execute(&[&list]);
    Some(structure)
}

/// A device-local buffer that shaders may write, starting in `state`; `what` it is for, as
/// `crate::host::note_buffer` logs it. Counted as ray tracing's (`crate::hostmem`): every
/// caller is.
#[track_caller]
fn buffer(size: u64, state: D3D12_RESOURCE_STATES, what: &'static str) -> Option<ID3D12Resource> {
    let host = host()?;
    // A piece of a heap of ours (`crate::heaps`): a build writes its
    // structure and uses its scratch as it likes, and the decoded inputs and
    // instance arrays are written before the build reads them.
    if let Some(made) = crate::heaps::buffer(
        &host.device,
        crate::heaps::Kind::Card,
        crate::hostmem::Pool::RayTracing,
        size.max(256).next_multiple_of(256),
        state,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ) {
        crate::host::note_buffer(what, &made, size);
        return Some(made);
    }
    crate::made::at(what, size);
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256).next_multiple_of(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a buffer.
    let r = unsafe {
        host.device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
    };
    match r {
        Ok(()) => made.inspect(|b| {
            crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, b);
            crate::host::note_buffer(what, b, size);
        }),
        Err(e) => {
            C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(error = %e, size, "host ray tracing: no buffer");
            None
        }
    }
}

// ---- counts ----

static TIER: AtomicU64 = AtomicU64::new(0);

const C_BUILDS: usize = 0;
const C_UPDATES: usize = 1;
const C_REHYDRATES: usize = 2;
const C_COPIES: usize = 3;
const C_UPDATE_WITHOUT: usize = 4;
const C_TOPS: usize = 5;
const C_FREED: usize = 6;
const C_FREED_OTHER: usize = 7;
const C_COPY_WITHOUT: usize = 8;
const C_NO_MEMORY: usize = 9;
const C_NO_LIST: usize = 10;
const C_IN_PLACE: usize = 11;
const C_DECODED: usize = 12;
/// Geometries of vertex format 16 decoded, and their vertices.
const C_POSITIONS: usize = 13;
const C_POSITION_VERTICES: usize = 14;
/// Decoder dispatches saved by sharing the preceding result in the same call.
#[cfg(feature = "diagnostics")]
static DECODES_REUSED: AtomicU64 = AtomicU64::new(0);
/// The title's build, rehydrate and copy calls.
const C_CALL_BUILDS: usize = 15;
const C_CALL_REHYDRATES: usize = 16;
const C_CALL_COPIES: usize = 17;
/// Copies in the compacting mode made as host compactions, and their bytes before
/// and after; such copies made as clones because the source was built without
/// ALLOW_COMPACTION, or because its compacted size was not read back yet; copies of a mode
/// other than clone and compact (made as clones).
const C_COMPACTED: usize = 18;
const C_COMPACTED_FROM: usize = 19;
const C_COMPACTED_TO: usize = 20;
const C_COMPACT_UNFLAGGED: usize = 21;
const C_COMPACT_UNREAD: usize = 22;
const C_COPY_OTHER_MODE: usize = 23;
/// The title's post-build asks for a compacted size, the ones given (copied into
/// its destination), the ones of a structure built without ALLOW_COMPACTION, the ones whose
/// destination has no copy the title reads back (none, the GPU's own memory, a buffer
/// object's upload); asks of another info type.
const C_POST_ASKED: usize = 24;
const C_POST_GIVEN: usize = 25;
const C_POST_UNFLAGGED: usize = 26;
const C_POST_NO_COPY: usize = 27;
const C_POST_OTHER_TYPE: usize = 28;
/// Compacted-size asks of a structure built with ALLOW_COMPACTION whose call's
/// post-build buffer could not be made.
const C_POST_NO_BUFFER: usize = 29;
/// Geometry transforms put in lists' upload memory at the title's call ([`place_transforms`]).
const C_TRANSFORMS: usize = 30;
/// The title's prebuilds answered with the host's sizes, of a bottom level and of a top level;
/// answered by the console library (no host ray tracing); given a stream description.
const C_PREBUILD_BOTTOM: usize = 31;
const C_PREBUILD_TOP: usize = 32;
const C_PREBUILD_CONSOLE: usize = 33;
const C_PREBUILD_STREAM: usize = 34;
/// Structures ended with the streamed memory their title address lies in ([`released`]), and
/// of them those that lay in no [`Slab`] (made by no rehydrate: none is expected there);
/// rehydrates at an address where a structure stands ([`rehydrated`]); instances of a top-level
/// build naming a structure ended with its memory (diagnostics builds, [`count_instances`]);
/// [`Slab`]s made and released.
const C_ENDED_WITH_MEMORY: usize = 35;
const C_ENDED_UNLEASED: usize = 36;
const C_REHYDRATE_OVER: usize = 37;
#[cfg(feature = "diagnostics")]
const C_NAMED_ENDED: usize = 38;
const C_SLABS_MADE: usize = 39;
const C_SLABS_RELEASED: usize = 40;
/// The title's structure memory ([`block`], [`freed`]): blocks made as host buffers,
/// released at the title's free, made by the title's own function (no buffer could be made);
/// builds and copies refused because the host's size is larger than the range the title gave
/// them, and because their address is in no range the title handed out of a block of ours;
/// frees of an address that is neither a range the arena handed out nor a block; buffers kept
/// aside for meeting streamed memory's range.
const C_BLOCKS_MADE: usize = 41;
const C_BLOCKS_RELEASED: usize = 42;
const C_BLOCKS_TITLE: usize = 43;
const C_LARGER: usize = 44;
const C_UNPLACED: usize = 45;
const C_FREED_NEITHER: usize = 46;
const C_ASIDE: usize = 47;
/// Builds refused for their scratch ([`title_scratch`]): the description names none, the
/// address is in no memory the card owns, the range is smaller than the host's need, the host
/// address is not on 256 bytes.
const C_SCRATCH_NONE: usize = 48;
const C_SCRATCH_NOT_OWNED: usize = 49;
const C_SCRATCH_SHORT: usize = 50;
const C_SCRATCH_UNALIGNED: usize = 51;
/// Updates of a structure whose update before left another compacted size than its full
/// build's ([`Structure::resized`]).
const C_UPDATE_RESIZED: usize = 52;
/// Compaction requests made as full-size clones for NVIDIA under Wine.
const C_COMPACT_WHOLE: usize = 53;
/// Refusals of a build by [`Refusal`], from here; then prebuilds answered 0, by [`Refusal`],
/// from [`C_PREBUILD_ZERO`].
const C_REFUSED: usize = 54;
/// Structure buffers made before streamed memory's range was reserved that meet it
/// ([`window_opened`]; a total, not a count since the last report).
static MET_AT_OPEN: AtomicU64 = AtomicU64::new(0);
const C_PREBUILD_ZERO: usize = C_REFUSED + Refusal::ALL.len();
static C: [AtomicU64; C_PREBUILD_ZERO + Refusal::ALL.len()] = [const { AtomicU64::new(0) }; C_PREBUILD_ZERO + Refusal::ALL.len()];

/// Per program of the site table (`larp_shader::emit::sites::program`): its structure
/// views bound to a host top level, to the empty one, its dispatches dropped before the host
/// side was ready, and its dispatches bound with its walks.
const P_BOUND_HOST: usize = 0;
const P_BOUND_EMPTY: usize = 1;
const P_DROPPED: usize = 2;
const P_WALKS_BOUND: usize = 3;
static P: [[AtomicU64; 4]; larp_shader::emit::sites::PROGRAMS] =
    [const { [const { AtomicU64::new(0) }; 4] }; larp_shader::emit::sites::PROGRAMS];

/// The same counts (the first three) for each program outside the table whose structure
/// views its replacement declares (`shader_replace`, `<hash>.<stage>.views`), by hash, since
/// the last report.
#[cfg(feature = "diagnostics")]
static DECLARED: Mutex<Vec<(String, [u64; 3])>> = Mutex::new(Vec::new());

/// Counts `what` for the program with this hash (as logs name it): in [`P`] if it is in the
/// table, else (diagnostics builds) in [`DECLARED`]: a structure slot outside the table is
/// one a replacement declares.
fn count(hash: &str, what: usize) {
    if let Some(k) = u64::from_str_radix(hash, 16).ok().and_then(larp_shader::emit::sites::program) {
        P[k][what].fetch_add(1, Ordering::Relaxed);
        return;
    }
    #[cfg(feature = "diagnostics")]
    if what < 3 {
        let mut d = DECLARED.lock().unwrap_or_else(|e| e.into_inner());
        match d.iter_mut().find(|e| e.0 == hash) {
            Some(e) => e.1[what] += 1,
            None => {
                let mut n = [0; 3];
                n[what] = 1;
                d.push((hash.to_owned(), n));
            }
        }
    }
}
/// Bytes of the layer's own scratch (a rehydrate call's builds) of one call, the most.
static SCRATCH_MOST: AtomicU64 = AtomicU64::new(0);

/// Why a structure gets no host structure. Those [`header`] and [`describe`] find (a format, a
/// stride, procedural, the layout, a description that cannot be read) are of the description
/// alone, and the prebuild answers 0 for them; the others only a build's buffers show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refusal {
    VertexFormat,
    IndexFormat,
    /// A stride that is not a multiple of the vertex format's component (the description), or
    /// a buffer's host address that is not on its element's size (the build).
    Alignment,
    /// A vertex, index or instance buffer with no host copy.
    NoCopy,
    Procedural,
    /// Descriptions through an array of pointers.
    Layout,
    /// A description that cannot be read.
    Unreadable,
    /// Vertex format 16 whose header (the 32 bytes before the vertex buffer) is not readable
    /// title memory.
    Header,
}

impl Refusal {
    const ALL: [Refusal; 8] = [
        Refusal::VertexFormat,
        Refusal::IndexFormat,
        Refusal::Alignment,
        Refusal::NoCopy,
        Refusal::Procedural,
        Refusal::Layout,
        Refusal::Unreadable,
        Refusal::Header,
    ];

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Refusal::VertexFormat => "vertex format",
            Refusal::IndexFormat => "index format",
            Refusal::Alignment => "alignment",
            Refusal::NoCopy => "no host copy",
            Refusal::Procedural => "procedural",
            Refusal::Layout => "array of pointers",
            Refusal::Unreadable => "unreadable",
            Refusal::Header => "format 16 header",
        }
    }

    fn index(self) -> usize {
        Refusal::ALL.iter().position(|r| *r == self).unwrap_or(0)
    }

    /// A build refused.
    fn count(self) {
        C[C_REFUSED + self.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// A prebuild answered 0.
    fn zero(self) {
        C[C_PREBUILD_ZERO + self.index()].fetch_add(1, Ordering::Relaxed);
    }
}

// ---- the map ----

/// The layer's record of a host structure, by its name in [`MAP`].
struct Structure {
    /// The buffer it lies in: the [`Block`] of the title's structure memory its name lies in, or
    /// its [`Slab`]'s ([`lease`](Structure::lease)).
    resource: ID3D12Resource,
    /// Its card address: its name for one the title allocates, its range's for a prebuilt one.
    gpu: u64,
    /// The host's size of it.
    size: u64,
    /// Its range of a [`Slab`] for a rehydrate or an oversized bottom level.
    lease: Option<Arc<Lease>>,
    /// One the title allocates in a reserved [`Block`]: the span of its bytes ([`placed`]), held
    /// by the record, the top levels built over it ([`Holds`]) and every list and heap slot that
    /// names it. `None` in a slab or a block made whole.
    span: Option<Arc<Span>>,
    top: bool,
    /// Built with `ALLOW_UPDATE`.
    updatable: bool,
    /// Host build flags (without `PERFORM_UPDATE`) used when this structure was built,
    /// checked before permitting an in-place `PERFORM_UPDATE` (larp #5464).
    build_flags: u32,
    /// Stable signature of the geometry/instance layout used when this structure was built,
    /// checked before permitting an in-place `PERFORM_UPDATE` (larp #5464).
    geom_sig: u64,
    /// A top level: the bottom levels alive when it was built (what its instances may name).
    holds: Option<Arc<Holds>>,
    /// A bottom level's copy of its positions, a top level's instance
    /// array (none for a bottom level whose copy was refused, or with no triangles).
    range: Option<Arc<Range>>,
    /// A top level: the copies of the bottom levels alive when it was built.
    ranges: Option<Arc<Vec<Arc<Range>>>>,
    /// Built with `ALLOW_COMPACTION` (a clone keeps the flag; a compacted structure is not
    /// compacted again).
    compactable: bool,
    /// Where the compacted size of the full build is written (a [`PostBuild`]
    /// and its qword). Retained for the title's readback and comparison with
    /// later updates. Only a non-refitted structure can compact from this size.
    compacted: Option<(Arc<PostBuild>, u32)>,
    /// An update without a fresh query (including the NVIDIA workaround)
    /// cannot use the full build's size. Clones inherit this distinction.
    refitted: bool,
    /// An updated structure: where its newest update's compacted size is written.
    updated: Option<(Arc<PostBuild>, u32)>,
}

impl Structure {
    fn update_source(&self) -> (bool, bool, u32, u64) {
        (self.top, self.updatable, self.build_flags, self.geom_sig)
    }

    /// The size in `slot`, zero until the GPU or the recording CPU writes it.
    fn qword(slot: &(Arc<PostBuild>, u32)) -> u64 {
        // SAFETY: the mapping of a buffer of at least `slot + 1` qwords, alive while `post` is;
        // the GPU writes it whole or the CPU fills it before publishing the structure.
        unsafe { std::ptr::read_volatile(slot.0.data.cast::<u64>().add(slot.1 as usize)) }
    }

    /// Never fall back to an older, possibly smaller result while the latest
    /// update is pending. Without its own query the safe fallback is a clone.
    fn compacted_size(&self) -> Option<u64> {
        checked_compacted_size(self.size, self.refitted, self.compacted.as_ref(), self.updated.as_ref(), Self::qword)
    }

    /// Its newest update's compacted size, written, is not its full build's.
    fn resized(&self) -> bool {
        let written = |slot: &Option<(Arc<PostBuild>, u32)>| slot.as_ref().map(Self::qword).filter(|&n| n != 0);
        matches!((written(&self.updated), written(&self.compacted)), (Some(update), Some(build)) if update != build)
    }
}

fn checked_compacted_size<T>(
    size: u64,
    refitted: bool,
    build: Option<&T>,
    update: Option<&T>,
    read: impl FnOnce(&T) -> u64,
) -> Option<u64> {
    let current = if refitted { update } else { build };
    current.map(read).filter(|&n| n != 0 && n <= size)
}

/// Half-open GPU ranges, after slab/arena translation. Refuse overflow
/// and invalid sizes rather than wrapping either end into a disjoint range.
fn disjoint_copy(source: u64, source_size: u64, dest: u64, dest_size: u64) -> bool {
    source_size != 0 && dest_size != 0
        && source.checked_add(source_size).zip(dest.checked_add(dest_size))
            .is_some_and(|(src_end, dst_end)| src_end <= dest || dst_end <= source)
}

/// A layer buffer the host builds of one call write their compacted sizes into
/// (D3D12 post-build information), a qword a structure built with `ALLOW_COMPACTION`: mapped,
/// zero until the GPU writes it or the CPU supplies the full size. Held by the structures
/// whose sizes it has (read at a compaction copy) and by the list that writes it.
struct PostBuild {
    resource: ID3D12Resource,
    data: *mut u8,
}

// SAFETY: D3D12 objects are free-threaded. Each mapped qword has a single writer:
// the GPU query or the recording CPU before publication under the map lock.
unsafe impl Send for PostBuild {}
// SAFETY: as above.
unsafe impl Sync for PostBuild {}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Structure {}

/// One immutable recording, including all transitive ownership in Structure.
/// An address can be freed and reused even with the very same resource and GPU VA.
/// The first build of each allocation therefore also gives it a unique epoch.
struct Generation<T = Structure> {
    allocation: u64,
    build: u64,
    list: u64,
    data: T,
}

impl<T> std::ops::Deref for Generation<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.data
    }
}

static NEXT_BUILD: AtomicU64 = AtomicU64::new(1);

/// Native DXR copies are already encoded when defer_host runs. Reject an
/// unordered source *before* encoding and protect it until the list can no
/// longer replay. Include writes to the companion position/instance array,
/// which can start before the structure itself is recorded.
#[derive(Default)]
struct CopyAccess {
    writers: smallvec::SmallVec<[u64; 1]>,
    readers: usize,
}

#[derive(Debug, PartialEq, Eq)]
enum CopySource {
    SameList,
    Pinned,
}

impl CopyAccess {
    fn write(&mut self, list: u64) -> bool {
        if self.readers != 0 {
            return false;
        }
        self.writers.push(list);
        true
    }

    fn read<T>(&mut self, versions: &Versions<T>, list: u64) -> Option<CopySource> {
        let source = versions.latest()?;
        if source.list == list {
            // The same native list always executes this writer before the copy.
            return Some(CopySource::SameList);
        }
        // A replay can be between two writes from the very same list, with
        // neither writer pending anymore. The list ID alone cannot distinguish
        // the intermediate submission from the final contents of the buffer.
        if versions.submitted.as_ref()?.build != source.build
            || !versions.pending.is_empty()
            || self.writers.len() > 1
            || self.writers.first().is_some_and(|&writer| writer != source.list)
        {
            return None;
        }
        self.readers += 1;
        Some(CopySource::Pinned)
    }
}

/// A submitted recording can still replay with different geometry. Its write
/// claim goes away only at HostList reset/release, after its last GPU use.
/// A clone must not inherit a query its producer could subsequently overwrite.
struct CopyPlan {
    compact: Option<u64>,
    size: u64,
    keep_query: bool,
}

/// Adapted from @lysergia25's larpcity/larp #6204 and @dekrom's #4021.
/// On NVIDIA under vkd3d-proton, refitting a compacted structure can fault
/// the GPU (Xid 13/109). The size answer and the copy must agree.
#[derive(Clone, Copy)]
struct RtHost {
    wine: bool,
    nvidia: bool,
}

impl RtHost {
    fn keep_whole(self, updatable: bool) -> bool {
        self.wine && self.nvidia && updatable
    }

    /// On NVIDIA under Wine/Proton, updatable structures are never compacted
    /// (`keep_whole`) and `resolved_build_flags` strips `ALLOW_COMPACTION` on
    /// `PERFORM_UPDATE`. Strip `ALLOW_COMPACTION` consistently on prebuild,
    /// initial build, and refit so `vkCmdBuildAccelerationStructuresKHR` never
    /// violates VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03667.
    fn gpu_build_flags(self, flags: u32) -> u32 {
        if self.keep_whole(flags & ALLOW_UPDATE != 0) {
            flags & !ALLOW_COMPACTION
        } else {
            flags
        }
    }

    fn order_position_copies(self, copied: bool) -> bool {
        self.wine && self.nvidia && copied
    }
}

/// Both kinds are copied to the title, but only a GPU slot gets a post-build query.
#[derive(Clone, Copy)]
struct SizeSlot {
    index: u32,
    query: bool,
}

impl SizeSlot {
    fn new(index: u32, keep_whole: bool, write_full_size: impl FnOnce()) -> Self {
        if keep_whole {
            write_full_size();
        }
        Self { index, query: !keep_whole }
    }
}

fn copy_plan<T>(
    versions: &Versions<T>,
    access: Option<&CopyAccess>,
    size: u64,
    compact_requested: bool,
    keep_whole: bool,
    query: impl FnOnce(&T) -> Option<u64>,
) -> CopyPlan {
    let stable = versions.submitted.as_ref().filter(|_| {
        versions.pending.is_empty() && access.is_none_or(|a| a.writers.is_empty())
    });
    let compact = stable.filter(|_| compact_requested && !keep_whole).and_then(|g| query(&g.data));
    CopyPlan { compact, size: compact.unwrap_or(size), keep_query: stable.is_some() }
}

static COPY_ACCESS: Mutex<BTreeMap<u64, CopyAccess>> = Mutex::new(BTreeMap::new());

/// Scoped to a native recording, including cancellation and repeated submission.
/// Acquire after MAP when nested. Never hold this lock over a list or MAP call.
struct ListAccess {
    list: u64,
    writes: Vec<u64>,
    read: Option<u64>,
}

impl ListAccess {
    fn new(list: u64) -> Self {
        Self { list, writes: Vec::new(), read: None }
    }

    fn write(&mut self, access: &mut BTreeMap<u64, CopyAccess>, at: u64) -> bool {
        if !access.entry(at).or_default().write(self.list) {
            return false;
        }
        self.writes.push(at);
        true
    }

    /// A rejected job in a mixed batch will never write, even on replay.
    /// Release just its claim, keeping any other writes to this address.
    fn recheck_scratch(&mut self, dest: u64, gpu: u64, range: u64, need: u64) -> Option<u64> {
        if checked_title_scratch(gpu, range, need).is_some() {
            return Some(gpu);
        }
        self.release(dest);
        None
    }

    /// Gives back one of this list's claims of `dest`: a job that will never
    /// write it, even on replay (its scratch failed, or [`publish_builds`] found
    /// another writer had overtaken it). Another claim of the same list on
    /// `dest` (another job of the batch) stays. Takes COPY_ACCESS: never under
    /// MAP or a list call.
    fn release(&mut self, dest: u64) {
        let i = self.writes.iter().position(|&at| at == dest).expect("claimed job");
        let mut cancelled = Self::new(self.list);
        cancelled.writes.push(self.writes.swap_remove(i));
    }

    fn copy<T>(&mut self, source: u64, versions: &Versions<T>, dest: u64) -> bool {
        let mut access = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        if !self.write(&mut access, dest) {
            return false;
        }
        match access.entry(source).or_default().read(versions, self.list) {
            Some(kind) => {
                self.read = (kind == CopySource::Pinned).then_some(source);
                true
            }
            None => false,
        }
    }
}

impl Drop for ListAccess {
    fn drop(&mut self) {
        if self.writes.is_empty() && self.read.is_none() {
            return;
        }
        let mut access = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        for at in self.writes.iter().copied().chain(self.read) {
            let Some(a) = access.get_mut(&at) else { continue };
            if self.read == Some(at) {
                a.readers -= 1;
            } else if let Some(i) = a.writers.iter().position(|&id| id == self.list) {
                a.writers.swap_remove(i);
            }
            if a.readers == 0 && a.writers.is_empty() {
                access.remove(&at);
            }
        }
    }
}

/// A list can be reset without running, submitted out of recording order,
/// or submitted more than once. Keep all outstanding recordings and the
/// actual last submitted writer. A replacement is speculative until submitted:
/// cancelling it must leave both the standing allocation and its slots intact.
struct Versions<T = Structure> {
    pending: smallvec::SmallVec<[Arc<Generation<T>>; 1]>,
    submitted: Option<Arc<Generation<T>>>,
    submission: u64,
    published: u64,
}

impl<T> Versions<T> {
    fn new() -> Self {
        Self { pending: smallvec::SmallVec::new(), submitted: None, submission: 0, published: 0 }
    }

    #[cfg(test)]
    fn record(&mut self, data: T) -> Arc<Generation<T>> {
        self.record_writer(data, false)
    }

    #[cfg(test)]
    fn record_writer(&mut self, data: T, replacement: bool) -> Arc<Generation<T>> {
        self.record_on(data, replacement, 0)
    }

    fn record_on(&mut self, data: T, replacement: bool, list: u64) -> Arc<Generation<T>> {
        let build = NEXT_BUILD.fetch_add(1, Ordering::Relaxed);
        let allocation = self.for_list(list).filter(|_| !replacement).map_or(build, |g| g.allocation);
        let g = Arc::new(Generation { allocation, build, list, data });
        self.pending.push(g.clone());
        g
    }

    fn latest(&self) -> Option<&Arc<Generation<T>>> {
        self.pending.last().into_iter().chain(self.submitted.as_ref()).max_by_key(|g| g.build)
    }

    /// Only earlier commands in this recording are ordered before its TLAS.
    /// A foreign recording can be cancelled even after we upload the table.
    fn for_list(&self, list: u64) -> Option<&Arc<Generation<T>>> {
        self.pending.iter().rev().find(|g| g.list == list).or(self.submitted.as_ref())
    }

    /// Whether another unsubmitted recording has a pending build on this address.
    /// A second recording must never refit against or share mutable slab/range
    /// memory with a foreign unsubmitted build that could be reordered or cancelled.
    fn has_foreign_pending(&self, list: u64) -> bool {
        self.pending.iter().any(|g| g.list != list)
    }

    fn readers(&self) -> impl Iterator<Item = &Arc<Generation<T>>> {
        self.pending.iter().chain(self.submitted.iter())
    }

    fn take_pending(&mut self, g: &Generation<T>) -> Option<Arc<Generation<T>>> {
        let i = self.pending.iter().position(|p| p.build == g.build)?;
        Some(self.pending.remove(i))
    }

    fn submit(&mut self, g: &Arc<Generation<T>>, replay: bool) -> Option<(u64, Option<Arc<Generation<T>>>)> {
        // Every pending writer is owned by its recording. A committed replacement
        // supersedes older leases, even if one of their lists is submitted late.
        if replay {
            if self.submitted.as_ref()?.allocation != g.allocation {
                return None;
            }
        } else if self.take_pending(g).is_none() {
            return None;
        }
        self.pending.retain(|p| p.allocation >= g.allocation);
        self.submission += 1;
        Some((self.submission, self.submitted.replace(g.clone())))
    }

    /// Claim the newest completion under MAP, atomically with the slot swap.
    /// Later submissions can still be in flight on every frame.
    fn publish(&mut self, g: &Generation<T>, submission: u64) -> bool {
        if submission <= self.published || submission > self.submission
            || self.submitted.as_ref().is_none_or(|s| s.allocation != g.allocation)
        {
            return false;
        }
        self.published = submission;
        true
    }
}

impl<T> std::ops::Deref for Versions<T> {
    type Target = Generation<T>;
    fn deref(&self) -> &Self::Target {
        self.latest().expect("empty allocation removed under MAP")
    }
}

type Structures = BTreeMap<u64, Versions>;

#[cfg(test)]
mod generation_tests {
    use super::{COPY_ACCESS, CopyAccess, CopySource, Generation, ListAccess, Versions, copy_plan};
    use std::sync::Arc;

    #[test]
    fn readers_keep_complete_a_b_c_owners_across_two_rebuilds() {
        // Stand-ins for a buffer, lease, span, BLAS set, positions and instance array.
        let owner = || std::array::from_fn::<_, 6, _>(|_| Arc::new(()));
        let mut v = Versions::<[Arc<()>; 6]>::new();
        let a = v.record(owner());
        let a_refs = a.data.each_ref().map(Arc::downgrade);
        let (first, _) = v.submit(&a, false).unwrap();
        let b = v.record(owner());
        let b_refs = b.data.each_ref().map(Arc::downgrade);
        let c = v.record(owner());
        assert_eq!(a.allocation, c.allocation);
        assert_ne!(b.build, c.build);
        assert!(v.publish(&a, first));
        let reader: Vec<_> = v.readers().cloned().collect();
        assert_eq!(reader.len(), 3);
        let (second, previous) = v.submit(&b, false).unwrap();
        assert!(Arc::ptr_eq(previous.as_ref().unwrap(), &a));
        assert!(v.publish(&b, second));
        assert!(!v.publish(&a, first));
        assert!(Arc::ptr_eq(v.latest().unwrap(), &c));
        let (third, prior) = v.submit(&c, false).unwrap();
        assert!(v.publish(&c, third));
        assert!(!v.publish(&b, second));
        drop((a, b, previous, prior));
        assert!(a_refs.iter().chain(&b_refs).all(|r| r.upgrade().is_some()));
        drop(reader);
        assert!(a_refs.iter().chain(&b_refs).all(|r| r.upgrade().is_none()));
        assert_eq!(v.readers().count(), 1);
    }

    #[test]
    fn delayed_submission_and_replay_publish_in_gpu_order() {
        let mut v = Versions::<&str>::new();
        let b = v.record("delayed");
        let c = v.record("first submitted");
        let (c1, _) = v.submit(&c, false).unwrap();
        assert_eq!(v.data, "first submitted");
        let (b1, old) = v.submit(&b, false).unwrap();
        assert!(Arc::ptr_eq(&old.unwrap(), &c));
        assert_eq!(v.data, "delayed");
        assert!(v.publish(&b, b1));
        assert!(!v.publish(&c, c1));
        let (c2, _) = v.submit(&c, true).unwrap();
        assert!(!v.publish(&c, c1));
        assert!(!v.publish(&b, b1));
        assert!(v.publish(&c, c2));
    }

    #[test]
    fn continuous_rebuilds_publish_with_two_submissions_in_flight() {
        let mut v = Versions::<usize>::new();
        let mut frames = Vec::new();
        for i in 0..12 {
            let g = v.record(i);
            let (submission, _) = v.submit(&g, false).unwrap();
            frames.push((g, submission));
            if i >= 2 {
                let (completed, fence) = &frames[i - 2];
                assert!(v.publish(completed, *fence));
                assert_eq!(v.published, submission - 2);
                assert!(!v.publish(completed, *fence));
            }
        }
    }

    #[test]
    fn foreign_tlas_uses_submitted_blas_while_replacement_can_be_cancelled() {
        let mut v = Versions::<u64>::new();
        let standing = v.record_on(0x1000, false, 1);
        assert!(v.for_list(2).is_none());
        v.submit(&standing, false).unwrap();
        let replacement = v.record_on(0x2000, true, 2);
        let other = v.record_on(0x3000, true, 3);
        assert!(Arc::ptr_eq(v.for_list(2).unwrap(), &replacement));
        let foreign = v.for_list(4).unwrap().clone();
        assert!(Arc::ptr_eq(&foreign, &standing));
        v.take_pending(&replacement).unwrap();
        assert!(Arc::ptr_eq(v.for_list(2).unwrap(), &standing));
        v.submit(&other, false).unwrap();
        assert!(Arc::ptr_eq(v.for_list(4).unwrap(), &other));
        assert_eq!(foreign.data, 0x1000);
    }

    #[test]
    fn rejected_title_scratch_preserves_submitted_and_unrelated_pending_builds() {
        let mut v = Versions::<u64>::new();
        let standing = v.record_on(4096, false, 1);
        let (submission, _) = v.submit(&standing, false).unwrap();
        let pending = v.record_on(2048, true, 2);
        let mut access = ListAccess::new(3);
        let (dest, other) = (0x7100, 0x7200);
        assert!(access.write(&mut COPY_ACCESS.lock().unwrap(), other));
        let mut prepare = |scratch: Option<(u64, u64)>| {
            let (gpu, range) = scratch?;
            assert!(access.write(&mut COPY_ACCESS.lock().unwrap(), dest));
            // The initial refit fits, but recording now requires a full build.
            access.recheck_scratch(dest, gpu, range, 1024)?;
            Some(v.record_on(1024, true, 3))
        };
        assert!(prepare(super::title_scratch(0, &[], 256)).is_none());
        assert!(prepare(super::checked_title_scratch(0x1001, 1024, 256)).is_none());
        assert!(prepare(super::checked_title_scratch(0x1000, 512, 256)).is_none());
        assert!(!COPY_ACCESS.lock().unwrap().contains_key(&dest));
        assert!(COPY_ACCESS.lock().unwrap().contains_key(&other));
        assert!(Arc::ptr_eq(v.for_list(3).unwrap(), &standing));
        assert!(Arc::ptr_eq(v.latest().unwrap(), &pending));
        assert_eq!(v.pending.len(), 1);
        assert!(v.publish(&standing, submission));
        assert_eq!(super::checked_title_scratch(0x1000, 1024, 1024), Some((0x1000, 1024)));
    }

    #[test]
    fn cancelled_larger_rehydrate_keeps_the_standing_lease() {
        let mut v = Versions::<(usize, Arc<()>)>::new();
        let a = v.record((256, Arc::new(())));
        let lease = Arc::downgrade(&a.data.1);
        v.submit(&a, false).unwrap();
        drop(a);
        // A scratch failure drops the unattached recording just like list reset.
        let b = v.record_writer((512, Arc::new(())), true);
        assert_ne!(v.submitted.as_ref().unwrap().allocation, b.allocation);
        let larger = Arc::downgrade(&b.data.1);
        v.take_pending(&b).unwrap();
        drop(b);
        assert_eq!(v.data.0, 256);
        assert!(Arc::ptr_eq(&v.data.1, &lease.upgrade().unwrap()));
        assert!(larger.upgrade().is_none());

        let delayed = v.record_writer((512, Arc::new(())), true);
        let committed = v.record_writer((1024, Arc::new(())), true);
        v.submit(&committed, false).unwrap();
        assert!(v.take_pending(&delayed).is_none());
        assert!(v.submit(&delayed, false).is_none());
        assert!(lease.upgrade().is_none());
        assert_eq!(v.data.0, 1024);
    }

    #[test]
    fn foreign_pending_writer_blocks_refit_and_allocation_inheritance() {
        let mut v = Versions::<u32>::new();
        let standing = v.record_on(100, true, 1);
        v.submit(&standing, false).unwrap();

        // List 10 records a pending replacement build (not yet submitted).
        let foreign = v.record_on(200, true, 10);
        assert!(v.has_foreign_pending(20));
        assert!(!v.has_foreign_pending(10));
        // List 20 must see the submitted standing build, never list 10's unsubmitted build.
        assert!(Arc::ptr_eq(v.for_list(20).unwrap(), &standing));
        assert!(Arc::ptr_eq(v.for_list(10).unwrap(), &foreign));

        // List 20 records a full build (`replacement = true`) with its own allocation,
        // never inheriting list 10's pending allocation.
        let own = v.record_on(300, true, 20);
        assert_ne!(own.allocation, foreign.allocation);
        assert_ne!(own.allocation, standing.allocation);

        // Even if list 20 submits before list 10, it supersedes list 10 cleanly
        // without ever having refitted against unbuilt memory.
        let (_, displaced) = v.submit(&own, false).unwrap();
        assert!(Arc::ptr_eq(&displaced.unwrap(), &standing));
        assert!(v.submit(&foreign, false).is_none());
        assert_eq!(v.submitted.as_ref().unwrap().data, 300);
    }

    #[test]
    fn describe_zeroes_index_count_when_index_format_is_unknown() {
        let mut raw = [0u8; 56];
        // type = 0 (triangles), flags = 0, transform = 0
        // index_format = 0 (UNKNOWN), vertex_format = 6 (R32G32B32_FLOAT)
        raw[16..20].copy_from_slice(&0u32.to_le_bytes());
        raw[20..24].copy_from_slice(&6u32.to_le_bytes());
        // indices = 36 (stale count from title), vertices = 12
        raw[24..28].copy_from_slice(&36u32.to_le_bytes());
        raw[28..32].copy_from_slice(&12u32.to_le_bytes());
        // ib = 0, vb = 0x1000, stride = 12
        raw[40..48].copy_from_slice(&0x1000u64.to_le_bytes());
        raw[48..56].copy_from_slice(&12u64.to_le_bytes());

        let described = super::describe(raw.as_ptr() as u64, 0x2000).unwrap();
        // SAFETY: Triangles geometry.
        let tri = unsafe { described.desc.Anonymous.Triangles };
        assert_eq!(tri.IndexFormat, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN);
        assert_eq!(tri.IndexCount, 0);
        assert_eq!(tri.IndexBuffer, 0);
        assert_eq!(tri.VertexCount, 12);
    }

    #[test]
    fn cancelling_a_smaller_source_cannot_leave_an_undersized_tlas_copy() {
        let mut v = Versions::<(usize, Arc<()>)>::new();
        let mut access = CopyAccess::default();
        let a = v.record_on((4096, Arc::new(())), false, 1);
        v.submit(&a, false).unwrap();
        let b = v.record_on((256, Arc::new(())), false, 2);
        assert_eq!(v.data.0, 256);
        assert!(!Arc::ptr_eq(&a.data.1, &b.data.1));
        // No native command or destination can be recorded from B on list 3.
        assert_eq!(access.read(&v, 3), None);
        v.take_pending(&b).unwrap();
        let withdrawn = Arc::downgrade(&b.data.1);
        drop(b);
        assert!(withdrawn.upgrade().is_none());
        assert_eq!(access.read(&v, 3), Some(CopySource::Pinned));
        assert_eq!(v.data.0, 4096);
        assert!(Arc::ptr_eq(&v.data.1, &a.data.1));
        // A later rebuild cannot change the encoded source, even on replay.
        assert!(!access.write(4));
    }

    #[test]
    fn reordered_copy_requires_a_guaranteed_writer_and_its_blas_owners() {
        let mut v = Versions::<(usize, Arc<()>)>::new();
        let mut access = CopyAccess::default();
        assert!(access.write(1));
        let a = v.record_on((4096, Arc::new(())), false, 1);
        v.submit(&a, false).unwrap();
        assert!(access.write(2));
        let b = v.record_on((256, Arc::new(())), false, 2);
        assert_eq!(access.read(&v, 3), None);
        // Only B's own list can guarantee the smaller build precedes its copy.
        assert_eq!(access.read(&v, 2), Some(CopySource::SameList));
        let copy = v.data.clone();
        assert_eq!(copy.0, 256);
        assert!(Arc::ptr_eq(&copy.1, &b.data.1));
        assert!(!Arc::ptr_eq(&copy.1, &a.data.1));
        v.submit(&b, false).unwrap();
        // The older list can still replay A between recording and submission.
        assert_eq!(access.read(&v, 3), None);
        v.submit(&a, true).unwrap();
        assert_eq!(v.data.0, 4096);
        assert!(Arc::ptr_eq(&v.data.1, &a.data.1));
        v.submit(&b, true).unwrap();
        assert!(Arc::ptr_eq(&v.data.1, &copy.1));
    }

    #[test]
    fn replayable_single_writer_compaction_uses_a_full_size_clone() {
        let mut v = Versions::<std::cell::Cell<u64>>::new();
        let mut access = CopyAccess::default();
        assert!(access.write(1));
        let source = v.record_on(std::cell::Cell::new(256), false, 1);
        v.submit(&source, false).unwrap();
        assert_eq!(access.read(&v, 2), Some(CopySource::Pinned));
        let plan = copy_plan(&v, Some(&access), 4096, true, false, |_| panic!("query can still change"));
        assert_eq!(plan.compact, None);
        assert_eq!(plan.size, 4096);
        assert!(!plan.keep_query);
        v.submit(&source, true).unwrap();
        source.data.set(2048);
        assert!(plan.size >= source.data.get());

        // Once the producer is reset the final query is safe to consume.
        access.writers.clear();
        let plan = copy_plan(&v, Some(&access), 4096, true, false, |n| Some(n.get()));
        assert_eq!(plan.compact, Some(2048));
        assert_eq!(plan.size, 2048);
        let clone = copy_plan(&v, Some(&access), 4096, false, false, |_| panic!("clone"));
        assert!(clone.keep_query);
        assert_eq!(clone.size, 4096);
    }

    #[test]
    fn cross_list_copy_cannot_sample_an_intermediate_replay_writer() {
        let mut v = Versions::<usize>::new();
        let mut access = CopyAccess::default();
        assert!(access.write(1));
        assert!(access.write(1));
        let a = v.record_on(256, false, 1);
        let b = v.record_on(4096, false, 1);
        v.submit(&a, false).unwrap();
        v.submit(&b, false).unwrap();
        v.submit(&a, true).unwrap();
        assert!(v.pending.is_empty());
        assert_eq!(access.read(&v, 2), None);
        v.submit(&b, true).unwrap();
        assert_eq!(v.data, 4096);
    }

    #[test]
    fn cross_list_copy_pins_release_independently_on_reset() {
        let (src, dst) = (0x1000, 0x2000);
        let mut v = Versions::<usize>::new();
        let a = v.record_on(4096, false, 1);
        v.submit(&a, false).unwrap();
        let mut first = ListAccess::new(2);
        let mut second = ListAccess::new(3);
        assert!(first.copy(src, &v, dst));
        assert!(second.copy(src, &v, dst + 4096));
        drop(first);
        let mut next = ListAccess::new(4);
        assert!(!next.write(&mut COPY_ACCESS.lock().unwrap(), src));
        drop(second);
        assert!(next.write(&mut COPY_ACCESS.lock().unwrap(), src));
        drop(next);
        let active = COPY_ACCESS.lock().unwrap();
        for at in [src, dst, dst + 4096] {
            assert!(!active.contains_key(&at));
        }
    }

    #[test]
    fn pending_replacement_keeps_publication_until_commit() {
        let mut v = Versions::<usize>::new();
        let first = v.record(1);
        let (fence, _) = v.submit(&first, false).unwrap();
        let next = v.record(2);
        let (later, _) = v.submit(&next, false).unwrap();
        let replacement = v.record_writer(3, true);
        assert!(v.publish(&first, fence));
        let (new_fence, _) = v.submit(&replacement, false).unwrap();
        assert!(!v.publish(&next, later));
        assert!(v.publish(&replacement, new_fence));
    }

    #[test]
    fn resetting_unsubmitted_lists_does_not_resurrect_cancelled_writers() {
        let mut v = Versions::<char>::new();
        let a = v.record('A');
        let (fence, _) = v.submit(&a, false).unwrap();
        let b = v.record('B');
        let c = v.record('C');
        v.take_pending(&b).unwrap();
        assert_eq!(v.data, 'C');
        v.take_pending(&c).unwrap();
        assert_eq!(v.data, 'A');
        assert!(v.submit(&b, false).is_none());
        assert!(v.submit(&c, false).is_none());
        assert!(v.publish(&a, fence));
        assert!(v.take_pending(&a).is_none());
        let mut unbuilt = Versions::<char>::new();
        let first = unbuilt.record('X');
        unbuilt.take_pending(&first).unwrap();
        assert!(unbuilt.latest().is_none());
        assert!(unbuilt.submit(&first, false).is_none());
    }

    #[test]
    fn free_before_remake_and_same_address_reuse_invalidate_every_old_callback() {
        let mut map = std::collections::BTreeMap::<u64, Versions<u64>>::new();
        let dest = 0x1000_u64;
        let slot = map.entry(dest).or_insert_with(Versions::new);
        let first = slot.record(dest);
        let delayed = slot.record(dest);
        let (fence, _) = slot.submit(&first, false).unwrap();
        let can_publish = |m: &mut std::collections::BTreeMap<u64, Versions<u64>>, g: &Generation<u64>| {
            m.get_mut(&dest).is_some_and(|s| s.publish(g, fence))
        };
        assert!(can_publish(&mut map, &first));
        map.remove(&dest);
        assert!(!can_publish(&mut map, &first));
        let replacement = map.entry(dest).or_insert_with(Versions::new);
        let copy = replacement.record(dest);
        assert_ne!(first.allocation, copy.allocation);
        assert_eq!(replacement.submit(&copy, false).unwrap().0, fence);
        assert!(replacement.submit(&delayed, false).is_none());
        assert!(replacement.submit(&first, true).is_none());
        assert!(!can_publish(&mut map, &first));
        assert!(can_publish(&mut map, &copy));
    }
}

/// The host structures by name, in address order: a card address in a [`Block`] for one the
/// title allocates, a title address of streamed memory for a prebuilt one (the two never meet:
/// [`structure_buffer`]). A range of streamed memory taken back finds the prebuilt structures
/// named in it ([`released`]); a block released, the structures in it ([`freed`]).
static MAP: std::sync::RwLock<Option<Structures>> = std::sync::RwLock::new(None);

/// The last answer of each post-build slot of the title's staging buffer (its
/// address): the layer buffer holding the compacted size and where in its mapping. The title
/// numbers the slots from 0 in every build call, so at most its per-call limit of them exist.
static SLOTS: Mutex<BTreeMap<u64, (Arc<PostBuild>, usize)>> = Mutex::new(BTreeMap::new());

/// The title copies `len` bytes from `from` to `to` on `l` (its `CopyBufferRegion`). True if
/// `from` is a post-build slot the host answered ([`give_sizes`]): the title's copy of a
/// compacted size into the entry's readback buffer, which its CPU reads through `Map`
/// (`tex_readback_first_qword_q`). The host's size is stored at `to` when this list has run, in
/// place of the copy (the slot's bytes in title memory are not the answer when the copy is
/// recorded).
pub(crate) fn size_copied(l: &HostList, to: usize, from: usize, len: u64) -> bool {
    if len != 8 {
        return false;
    }
    if off() && OFF_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).contains(&(from as u64)) {
        l.defer_write(to as *mut u8, crate::queue::Written::Value(OFF_SIZE), 8);
        C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
        return true;
    }
    let Some((post, at)) = SLOTS.lock().unwrap_or_else(|e| e.into_inner()).get(&(from as u64)).cloned() else {
        return false;
    };
    l.defer_write(to as *mut u8, crate::queue::Written::Mapped(at), 8);
    l.hold(Box::new(post));
    C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
    true
}

fn map() -> std::sync::RwLockWriteGuard<'static, Option<Structures>> {
    MAP.write().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn map_read() -> std::sync::RwLockReadGuard<'static, Option<Structures>> {
    MAP.read().unwrap_or_else(|e| e.into_inner())
}

/// Changes of what a top level's instance pass reads of the bottom levels in [`MAP`] (their
/// name, card address, buffer and copy), counted under the map's lock: [`live`] makes its
/// table again only after one.
static BOTTOMS: AtomicU64 = AtomicU64::new(1);

/// What the instance pass reads of a bottom level, with the chunks of its span (what a top
/// level built over it holds of its memory); `None` for a top level.
#[allow(clippy::type_complexity)]
fn bottom(s: &Structure) -> Option<(u64, usize, usize, Option<(u64, u32, u32)>)> {
    use windows::core::Interface;
    (!s.top).then(|| {
        (
            s.gpu,
            s.resource.as_raw() as usize,
            s.range.as_ref().map_or(0, |r| Arc::as_ptr(r) as usize),
            s.span.as_ref().map(|p| p.chunks()),
        )
    })
}

/// MAP precedes HEAP_SLOTS and COPY_ACCESS. Never call a command list,
/// retire, release a lease or remake a descriptor under these locks.
struct Displaced {
    versions: Versions,
    _shown: Vec<Shown>,
}

fn gone(m: &mut Structures, at: u64) -> Option<Displaced> {
    let versions = m.remove(&at)?;
    if versions.readers().any(|g| !g.top) {
        BOTTOMS.fetch_add(1, Ordering::Release);
    }
    let mut shown = Vec::new();
    if versions.submitted.as_ref().is_some_and(|g| g.top) {
        unshow(at, &mut shown);
    }
    Some(Displaced { versions, _shown: shown })
}

fn unshow(at: u64, shown: &mut Vec<Shown>) {
    if let Some(s) = heap_slots_mut().as_mut() {
        if let Some(old) = s.built.remove(&at) {
            shown.push(old);
        }
        for (title, now) in s.by_handle.values_mut() {
            if *title == at
                && let Some(old) = now.take()
            {
                shown.push(old);
            }
        }
    }
}

/// Resolves the generation visible to `list` (`for_list(list)`) together with
/// whether any foreign unsubmitted recording has a pending write on `at`.
fn current_for_list(at: u64, list: u64) -> (Option<Arc<Generation>>, bool) {
    let guard = map_read();
    let Some(versions) = guard.as_ref().and_then(|m| m.get(&at)) else {
        return (None, false);
    };
    (versions.for_list(list).cloned(), versions.has_foreign_pending(list))
}

/// A placement or copy can fail after consulting the title or driver.
/// Only invalidate the allocation we sized against, never a concurrent replacement.
fn discard_previous(at: u64, previous: Option<&Arc<Generation>>) {
    let Some(previous) = previous else { return };
    let old = {
        let mut guard = map();
        let Some(m) = guard.as_mut() else { return };
        if m.get(&at).is_none_or(|s| s.build != previous.build) {
            return;
        }
        gone(m, at)
    };
    ended(at, old);
}

fn discard(at: u64) {
    let old = map().as_mut().and_then(|m| gone(m, at));
    ended(at, old);
}

/// A batch is captured by a list's submission step, not by MAP. Clearing
/// an unsubmitted list drops the step and rolls back only its own builds.
/// The same batch keeps every writer and its input alive up to list reset.
#[derive(Default)]
struct Recordings {
    writes: Vec<(u64, Arc<Generation>)>,
    prior: Vec<Arc<Generation>>,
    submitted: std::sync::atomic::AtomicBool,
}

impl Recordings {
    fn put(&mut self, m: &mut Structures, at: u64, list: u64, data: Structure) {
        let old = m.get(&at);
        let base = old.and_then(|s| s.for_list(list));
        let changed = base.and_then(|g| bottom(g)) != bottom(&data);
        let replacement = base.is_none_or(|s| {
            s.top != data.top
                || s.gpu != data.gpu
                || s.resource != data.resource
                || s.lease.as_ref().map(Arc::as_ptr) != data.lease.as_ref().map(Arc::as_ptr)
        });
        if let Some(s) = old {
            self.prior.extend(s.readers().cloned());
        }
        let g = m.entry(at).or_insert_with(Versions::new).record_on(data, replacement, list);
        self.writes.push((at, g));
        if changed {
            BOTTOMS.fetch_add(1, Ordering::Release);
        }
        #[cfg(feature = "diagnostics")]
        with(&ENDED, |e| e.remove(&at));
    }

    fn attach(self, list: &HostList) {
        list.defer_host(move || self.submit());
    }

    fn submit(&self) {
        let replay = self.submitted.swap(true, Ordering::Relaxed);
        let mut old = Vec::new();
        let mut shown = Vec::new();
        let mut remakes = Vec::new();
        {
            let mut guard = map();
            let Some(m) = guard.as_mut() else { return };
            for (dest, g) in &self.writes {
                let Some(s) = m.get_mut(dest) else { continue };
                // Submission changes the default for foreign lists and may also
                // remove pending writers from superseded allocations.
                let changed = s.submitted.as_ref().and_then(|p| bottom(p)) != bottom(g)
                    || s.pending.iter().any(|p| p.allocation < g.allocation && bottom(p) != bottom(g));
                let Some((submission, previous)) = s.submit(g, replay) else { continue };
                if previous.as_ref().is_some_and(|p| p.top && p.allocation != g.allocation) {
                    unshow(*dest, &mut shown);
                }
                old.extend(previous);
                if changed {
                    BOTTOMS.fetch_add(1, Ordering::Release);
                }
                if g.top {
                    remakes.push(Remake { dest: *dest, generation: g.clone(), submission });
                }
            }
        }
        // STARTED includes this submission. Retiring here covers readers
        // submitted after recording and before this writer actually ran.
        if !old.is_empty() || !shown.is_empty() {
            crate::host::retire((old, shown));
        }
        if !remakes.is_empty() {
            H[H_RETIRED].fetch_add(remakes.len() as u64, Ordering::Relaxed);
            crate::host::retire(remakes);
        }
    }
}

impl Drop for Recordings {
    fn drop(&mut self) {
        if !self.submitted.load(Ordering::Relaxed) && !self.writes.is_empty() {
            let mut guard = map();
            let Some(m) = guard.as_mut() else { return };
            for (at, g) in self.writes.iter().rev() {
                let Some(s) = m.get_mut(at) else { continue };
                let before = s.for_list(g.list).and_then(|p| bottom(p));
                // self.writes still owns the removed generation.
                if s.take_pending(g).is_none() {
                    continue;
                }
                if s.latest().is_none() {
                    m.remove(at);
                }
                if before != m.get(at).and_then(|v| v.for_list(g.list)).and_then(|p| bottom(p)) {
                    BOTTOMS.fetch_add(1, Ordering::Release);
                }
            }
        }
    }
}

/// Byte layout of the packed GPU buffer holding a [`Live`] snapshot's `(table, offsets)`
/// arrays: `(offsets_byte_offset, total_buffer_bytes)` (#1444).
fn live_table_layout(table_words: usize, offset_words: usize) -> (u64, u64) {
    let table_bytes = (table_words as u64 * 8).max(16);
    let offsets_at = table_bytes.next_multiple_of(256);
    let offsets_bytes = (offset_words as u64 * 4).max(16);
    let total = (offsets_at + offsets_bytes).next_multiple_of(256);
    (offsets_at, total)
}

/// Minimum size of a bump-suballocated GPU slab holding [`LiveGpu`] snapshots (2 MiB).
const LIVE_SLAB_MIN: u64 = 2 << 20;

/// Append-only CPU-visible GPU slab for [`Live`] table/offset snapshots (#1444).
/// Placed in CPU-visible VRAM (`card_mapped_buffer`) when available so `INSTANCES`
/// binary-searches `table` in VRAM instead of across PCIe, with upload-buffer fallback.
struct LiveSlab {
    resource: Option<ID3D12Resource>,
    data: *mut u8,
    gpu: u64,
    cap: u64,
}
// SAFETY: D3D12 resources are free-threaded; each caller writes only its own disjoint slice.
unsafe impl Send for LiveSlab {}
// SAFETY: as above.
unsafe impl Sync for LiveSlab {}

impl Drop for LiveSlab {
    fn drop(&mut self) {
        if let Some(resource) = self.resource.take() {
            crate::host::retire(resource);
        }
    }
}

struct LiveSlabCursor {
    slab: Arc<LiveSlab>,
    used: u64,
}

static LIVE_SLAB: Mutex<Option<LiveSlabCursor>> = Mutex::new(None);

/// GPU-side slice of a [`Live`] snapshot's `table` and `offsets` arrays inside a [`LiveSlab`].
struct LiveGpu {
    slab: Arc<LiveSlab>,
    table_gpu: u64,
    offsets_gpu: u64,
}

fn upload_live_tables(table: &[u64], offsets: &[u32]) -> Option<LiveGpu> {
    let (offsets_at, total) = live_table_layout(table.len(), offsets.len());
    let existing = {
        let mut cur = LIVE_SLAB.lock().unwrap_or_else(|e| e.into_inner());
        cur.as_mut().and_then(|c| {
            let end = c.used.checked_add(total)?;
            if end <= c.slab.cap {
                let at = c.used;
                c.used = end;
                Some((c.slab.clone(), at))
            } else {
                None
            }
        })
    };
    let (slab, slice_at) = match existing {
        Some(pair) => pair,
        None => {
            let host = host()?;
            let cap = total.max(LIVE_SLAB_MIN);
            let (resource, data) = host
                .card_mapped_buffer(crate::hostmem::Pool::RayTracing, cap)
                .or_else(|| host.upload_buffer(crate::hostmem::Pool::RayTracing, cap))?;
            crate::host::name(&resource, || "host ray tracing: live bottom-level table slab".into());
            // SAFETY: a live buffer.
            let gpu = unsafe { resource.GetGPUVirtualAddress() };
            let slab = Arc::new(LiveSlab { resource: Some(resource), data, gpu, cap });
            let old = {
                let mut cur = LIVE_SLAB.lock().unwrap_or_else(|e| e.into_inner());
                cur.replace(LiveSlabCursor { slab: slab.clone(), used: total })
            };
            drop(old);
            (slab, 0)
        }
    };
    // SAFETY: `[slice_at, slice_at + total)` is exclusively carved inside `slab.data`.
    unsafe {
        let base_ptr = slab.data.add(slice_at as usize);
        if table.is_empty() {
            std::ptr::write_bytes(base_ptr, 0, 16);
        } else {
            std::ptr::copy_nonoverlapping(table.as_ptr().cast::<u8>(), base_ptr, table.len() * 8);
        }
        let offsets_ptr = base_ptr.add(offsets_at as usize);
        if offsets.is_empty() {
            std::ptr::write_bytes(offsets_ptr, 0, 16);
        } else {
            std::ptr::copy_nonoverlapping(offsets.as_ptr().cast::<u8>(), offsets_ptr, offsets.len() * 4);
        }
    }
    let base_gpu = slab.gpu + slice_at;
    Some(LiveGpu { slab, table_gpu: base_gpu, offsets_gpu: base_gpu + offsets_at })
}

/// The bottom levels alive, as a top level's instance pass reads them: the table of (name,
/// card address) in the order of the names (the two equal for a structure the title
/// allocates; the pass puts a prebuilt one's card address in place of its title address),
/// beside each entry the pool offset of its copy, a cached GPU buffer holding both arrays,
/// what a top level built from the table holds ([`Holds`]), and the copies' ranges.
struct Live {
    /// Shared across recordings only if pending writers cannot change any entry.
    list: Option<u64>,
    table: Vec<u64>,
    offsets: Vec<u32>,
    entries: u32,
    gpu: Option<LiveGpu>,
    holds: Arc<Holds>,
    ranges: Arc<Vec<Arc<Range>>>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Live {}
// SAFETY: as above.
unsafe impl Sync for Live {}

/// [`Live`]s made, for the report.
static TABLES: AtomicU64 = AtomicU64::new(0);

/// Scoped [`Live`]s kept at once: one per list recording top levels while
/// bottom-level builds are pending, so concurrent lists do not evict each other.
const LIVE_SCOPED: usize = 4;

/// The [`Live`]s made at one count of [`BOTTOMS`]: the one every list may
/// use, and those scoped to one list ([`Live::list`]). Entries of an older
/// count are let go of when one of a newer count is kept.
struct LiveCache<T> {
    at: u64,
    shared: Option<Arc<T>>,
    scoped: [Option<(u64, Arc<T>)>; LIVE_SCOPED],
    /// The scoped entry to replace next when all are taken.
    next: usize,
}

impl<T> LiveCache<T> {
    const fn new() -> Self {
        Self { at: 0, shared: None, scoped: [const { None }; LIVE_SCOPED], next: 0 }
    }

    /// The entry made at `at` that `list` may use.
    fn get(&self, at: u64, list: u64) -> Option<Arc<T>> {
        if self.at != at {
            return None;
        }
        if let Some(shared) = &self.shared {
            return Some(shared.clone());
        }
        self.scoped.iter().flatten().find(|(id, _)| *id == list).map(|(_, live)| live.clone())
    }

    /// Keeps `live`, made at `at` (scoped to `scope`, if any). What it lets go
    /// of is returned, to be dropped with no lock held.
    fn put(&mut self, at: u64, scope: Option<u64>, live: Arc<T>) -> Vec<Arc<T>> {
        let mut old = Vec::new();
        if self.at != at {
            if at < self.at {
                // Made from an older map than one kept: not kept.
                return old;
            }
            self.at = at;
            old.extend(self.shared.take());
            old.extend(self.scoped.iter_mut().filter_map(|e| e.take().map(|(_, l)| l)));
            self.next = 0;
        }
        match scope {
            None => old.extend(self.shared.replace(live)),
            Some(list) => {
                let i = self.scoped.iter().position(|e| e.as_ref().is_some_and(|(id, _)| *id == list))
                    .or_else(|| self.scoped.iter().position(Option::is_none))
                    .unwrap_or_else(|| {
                        let i = self.next;
                        self.next = (i + 1) % LIVE_SCOPED;
                        i
                    });
                old.extend(self.scoped[i].replace((list, live)).map(|(_, l)| l));
            }
        }
        old
    }
}

/// The [`Live`]s made last and the count of [`BOTTOMS`] they were made at.
static LIVE: std::sync::RwLock<LiveCache<Live>> = std::sync::RwLock::new(LiveCache::new());

/// The bottom levels alive now ([`Live`]): one made while no bottom level changed since that
/// `list` may use, else made here (the map is locked for the reading of its entries only).
fn live(list: u64) -> Arc<Live> {
    let current = BOTTOMS.load(Ordering::Acquire);
    if let Some(live) = LIVE.read().unwrap_or_else(|e| e.into_inner()).get(current, list) {
        return live;
    }
    let mut kept = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let (at, scoped, table, offsets, buffers, ranges, leases, spans) = {
        let m = map_read();
        let at = BOTTOMS.load(Ordering::Acquire);
        if let Some(live) = kept.get(at, list) {
            return live;
        }
        let mut scoped = false;
        let cap = m.as_ref().map_or(0, BTreeMap::len);
        let mut table: Vec<u64> = Vec::with_capacity(cap * 2);
        let mut offsets: Vec<u32> = Vec::with_capacity(cap);
        let mut seen_bufs: crate::host::FastSet<usize> = crate::host::FastSet::default();
        let mut buffers: Vec<ID3D12Resource> = Vec::with_capacity(32);
        let mut ranges: Vec<Arc<Range>> = Vec::with_capacity(cap);
        // Leases (prebuilt levels) and spans (reserved blocks) are each a
        // part of the levels: grown as found, not sized for every entry.
        let mut leases: Vec<Arc<Lease>> = Vec::new();
        let mut spans: Vec<Arc<Span>> = Vec::new();
        if let Some(m) = m.as_ref() {
            // Single pass directly into output vectors, deduplicating slab
            // ID3D12Resources by raw COM pointer BEFORE cloning (avoids thousands
            // of redundant COM AddRef/Release + Arc refcount bounces per BLAS update).
            for (&a, versions) in m {
                if !scoped && !versions.pending.is_empty() {
                    let submitted = versions.submitted.as_ref().and_then(|g| bottom(g));
                    scoped = versions.pending.iter().any(|g| bottom(g) != submitted);
                }
                let Some(s) = versions.for_list(list).filter(|g| !g.top) else { continue };
                table.push(a);
                table.push(s.gpu);
                offsets.push(s.range.as_ref().map_or(NONE, |r| r.at as u32));
                if seen_bufs.insert(s.resource.as_raw() as usize) {
                    buffers.push(s.resource.clone());
                }
                if let Some(r) = &s.range {
                    ranges.push(r.clone());
                }
                if let Some(l) = &s.lease {
                    leases.push(l.clone());
                }
                if let Some(sp) = &s.span {
                    spans.push(sp.clone());
                }
            }
        }
        (at, scoped, table, offsets, buffers, ranges, leases, spans)
    };
    let entries = (table.len() / 2) as u32;
    let gpu = upload_live_tables(&table, &offsets);
    #[cfg(not(feature = "diagnostics"))]
    let (table, offsets) = if gpu.is_some() { (Vec::new(), Vec::new()) } else { (table, offsets) };
    let live = Arc::new(Live {
        list: scoped.then_some(list),
        table,
        offsets,
        entries,
        gpu,
        ranges: Arc::new(ranges),
        holds: Arc::new(Holds { buffers, leases, spans }),
    });
    TABLES.fetch_add(1, Ordering::Relaxed);
    let old = kept.put(at, live.list, live.clone());
    drop(kept);
    drop(old);
    live
}

/// The instances in a build call can use one immutable upload until the
/// BLAS map changes. Keep the snapshot alive so its identity cannot be
/// reused for a different table.
fn instance_table<T>(
    cached: &mut Option<(Arc<T>, [u64; 2])>,
    snapshot: &Arc<T>,
    upload: impl FnOnce(&T) -> Option<[u64; 2]>,
) -> Option<[u64; 2]> {
    if let Some((old, addresses)) = cached
        && Arc::ptr_eq(old, snapshot)
    {
        return Some(*addresses);
    }
    let addresses = upload(snapshot)?;
    *cached = Some((snapshot.clone(), addresses));
    Some(addresses)
}

fn upload_instance_table(list: &HostList, live: &Live) -> Option<[u64; 2]> {
    if let Some(gpu) = &live.gpu
        && let Some(res) = &gpu.slab.resource
    {
        list.keep(res);
        return Some([gpu.table_gpu, gpu.offsets_gpu]);
    }
    // Fallback when LiveSlab allocation failed: pack into per-list upload scratch.
    let offsets_at = (live.table.len() * size_of::<u64>()).max(16);
    let size = offsets_at + (live.offsets.len() * size_of::<u32>()).max(16);
    let (gpu, data) = list.scratch(size as u64)?;
    // SAFETY: the list holds `size` upload bytes and the two slices fit
    // in disjoint regions of that allocation.
    unsafe {
        std::ptr::copy_nonoverlapping(live.table.as_ptr(), data.cast(), live.table.len());
        std::ptr::copy_nonoverlapping(live.offsets.as_ptr(), data.add(offsets_at).cast(), live.offsets.len());
    }
    Some([gpu, gpu + offsets_at as u64])
}

/// What a top level holds of the bottom levels alive when it was built ([`Live`]): the buffers
/// they lie in, each once (the arena's [`Block`], the [`Slab`]s), the prebuilt ones'
/// ranges ([`Lease`]) and the spans of the others' bytes in a reserved block ([`Span`]), so
/// that no buffer a top level's instances may name is released, no slab range is another
/// structure's, and no chunk of a bottom level's memory is unmapped, while the top level stands
/// or a list that built or used it is not reset (a top-level build may read its bottom levels).
/// (A range of the arena is the title's to hand out again, by its own order.)
struct Holds {
    #[allow(dead_code)]
    buffers: Vec<ID3D12Resource>,
    #[allow(dead_code)]
    leases: Vec<Arc<Lease>>,
    #[allow(dead_code)]
    spans: Vec<Arc<Span>>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Holds {}
// SAFETY: as above.
unsafe impl Sync for Holds {}

/// Hold one complete generation per recording, including the instance array,
/// position ranges, leases and spans. Never deduplicate by a reusable GPU VA.
fn keep_generation(list: &HostList, g: Arc<Generation>) {
    if list.first(Arc::as_ptr(&g) as usize) {
        list.hold(Box::new(g));
    }
}

/// The recorded binding may run before, between, or after queued rebuilds.
/// Snapshot both the submitted owner and all still-recordable generations.
/// A later writer retires the previous submitted owner behind the GPU fence.
fn readers(title: u64) -> smallvec::SmallVec<[Arc<Generation>; 4]> {
    let guard = map_read();
    let Some(s) = guard.as_ref().and_then(|m| m.get(&title)).filter(|s| s.top) else {
        return smallvec::SmallVec::new();
    };
    let slots = heap_slots();
    let built = slots.as_ref().and_then(|h| h.built.get(&title)).and_then(|shown| shown.generation.as_ref());
    let mut held = smallvec::SmallVec::new();
    readers_into(s, built, &mut held);
    held
}

/// [`readers`] of the top level `s` with `built` (its last published generation in
/// [`HEAP_SLOTS`]), appended to `held`: the newest, every other outstanding one, and `built`
/// if neither is it. The caller holds MAP (read) and then HEAP_SLOTS, in that order.
fn readers_into<T, A: smallvec::Array<Item = Arc<Generation<T>>>>(
    s: &Versions<T>,
    built: Option<&Arc<Generation<T>>>,
    held: &mut smallvec::SmallVec<A>,
) {
    let start = held.len();
    held.push(s.latest().unwrap().clone());
    held.extend(s.readers().filter(|g| g.build != s.build).cloned());
    if let Some(g) = built
        && !held[start..].iter().any(|owner| Arc::ptr_eq(owner, g))
    {
        held.push(g.clone());
    }
}

/// The distinct title addresses of a dispatch's heap slots: the first 32
/// inline (a frame's views of top levels are few), the rest in a set.
#[derive(Default)]
struct Titles {
    inline: [u64; 32],
    len: usize,
    spill: crate::host::FastSet<u64>,
}

impl Titles {
    /// True the first time `title` is inserted.
    fn insert(&mut self, title: u64) -> bool {
        if self.inline[..self.len].contains(&title) {
            return false;
        }
        if self.len < self.inline.len() {
            self.inline[self.len] = title;
            self.len += 1;
            return true;
        }
        self.spill.insert(title)
    }

    fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.inline[..self.len].iter().copied().chain(self.spill.iter().copied())
    }
}

/// The record at `at` ends, as the title gives the memory there back (counted: a structure
/// was there, or none was).
fn end_at(at: u64) {
    let gone = map().as_mut().and_then(|m| gone(m, at));
    C[if gone.is_some() { C_FREED } else { C_FREED_OTHER }].fetch_add(1, Ordering::Relaxed);
    ended(at, gone);
}

/// The structure at `at`, taken out of the map, ends: the heap slots that show it stop, and the
/// diagnostics' records of it. Dropped here, with no lock of this module held: its buffer, and
/// its range of a [`Slab`], live on while a top level or a list holds them.
fn ended(_at: u64, gone: Option<Displaced>) {
    #[cfg(feature = "diagnostics")]
    {
        with(&MADE, |m| m.remove(&_at));
        with(&TOPS, |m| m.remove(&_at));
    }
    if let Some(old) = gone {
        crate::host::retire(old);
    }
}

/// The streaming allocator takes back `[at, at + len)` of its arena (`crate::pager`, a block or
/// a small page's slots, beside `crate::pieces::released`): the structures named in it end, as
/// [`freed`] ends one. On the console a prebuilt structure is bytes of its resource's memory
/// and goes with it; the title frees none. A structure the title
/// allocates is named by a card address, which never lies in streamed memory's range
/// ([`structure_buffer`]), so only prebuilt ones are found here (any other is counted).
///
/// Called under the title's pager lock and the allocator's, from a title thread: this module's
/// locks are taken in MAP -> HEAP_SLOTS order. Retirement and resource drops
/// happen outside both locks. Neither is held when acquiring the pager's locks.
pub(crate) fn released(at: usize, len: usize) {
    if made().is_none() || len == 0 {
        return;
    }
    let (from, to) = (at as u64, at as u64 + len as u64);
    let ended_here: Vec<(u64, Displaced)> = {
        let mut m = map();
        let Some(m) = m.as_mut() else { return };
        let names: Vec<u64> = m.range(from..to).map(|(&a, _)| a).collect();
        names.into_iter().filter_map(|a| gone(m, a).map(|s| (a, s))).collect()
    };
    for (name, s) in ended_here {
        C[C_ENDED_WITH_MEMORY].fetch_add(1, Ordering::Relaxed);
        if s.versions.lease.is_none() {
            C[C_ENDED_UNLEASED].fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        with(&ENDED, |e| e.insert(name, ()));
        ended(name, Some(s));
    }
}

/// The host GPU address of the top level a structure view names, for a translated query
/// (`draw.rs`): the mapped host structure, or our empty one unless an
/// unbuilt dispatch is skipped ([`drop_unbuilt`]). The structure is kept alive with
/// what it holds until `list` is reset. `None` before [`Ready`] is made: the dispatch is
/// dropped. Counted for the program `hash` (as logs name it), whose structure view `view`
/// (its slot: `sites::view_slot` for a program of the table, the `k` a replacement's
/// declaration gives otherwise) this is.
///
/// Beside it, from the same look-up, the address of that top level's instance array
/// ([`SLOT_INSTANCES`]): for the empty top level, or one with no instances, the pool's start
/// (a top level with no instances has no hit, so it is not read).
pub(crate) fn structure(list: &HostList, title: Option<u64>, hash: &str, view: u32) -> Option<(u64, u64)> {
    #[cfg(feature = "diagnostics")]
    if let (Some(t), Some(k)) = (title, u64::from_str_radix(hash, 16).ok().and_then(larp_shader::emit::sites::program)) {
        with(&BOUND_TOPS, |m| m.insert((k, view), t));
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = view;
    let ready = made();
    let Some(ready) = ready else {
        count(hash, P_DROPPED);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "host ray tracing: a program translated with ray queries is dispatched before the host side is ready \
                 (no builder call yet, the builder not hooked, or the tier refused): its dispatches are dropped until it is"
            );
        });
        return None;
    };
    list.note_rt_read();
    let pool = ready.copies.gpu;
    if let Some(title) = title {
        let held = readers(title);
        if let Some(s) = held.first() {
            let binding = (s.gpu, pool + s.range.as_ref().map_or(0, |r| r.at));
            for g in held {
                keep_generation(list, g);
            }
            count(hash, P_BOUND_HOST);
            return Some(binding);
        }
    }
    // A top level in the title's structure memory whose first build has not been recorded
    // yet: the dispatch is dropped until it has been, not bound to the empty one (SousaTrashBin
    // 747eec1). With a warm driver cache the title's first builds are recorded before the first
    // dispatches that trace them. With a cold cache (the driver making pipelines as they are
    // first used) the builds are recorded seconds later, and a program that traces the empty
    // top level there never ends: 3592426e3e9142d8 (Primary_GatherVBuffer_WithFar), the first
    // world frames after a driver cache rebuild, device removed 0x887A0006. A view of an
    // address outside that memory still gets the empty one. `LARP_DROP_UNBUILT_RT=0` binds the
    // empty one as before.
    if drop_unbuilt()
        && let Some(t) = title.filter(|&t| t != 0 && in_structure_memory(t))
    {
        count(hash, P_DROPPED);
        dropped_unbuilt(hash, t, "a top level in the title's structure memory not built yet");
        return None;
    }
    list.keep(&ready.empty);
    count(hash, P_BOUND_EMPTY);
    Some((ready.empty_gpu, pool))
}

/// Whether `at` lies in a block of the title's structure memory ([`Block`], named by its card
/// address): a top level the title allocated, built or not.
fn in_structure_memory(at: u64) -> bool {
    let b = blocks();
    b.by_gpu.range(..=at).next_back().is_some_and(|(&gpu, block)| at - gpu < block.width)
}

/// Radeon can hang while tracing a top level that is still waiting
/// for its first build (vodka-rdna 48c2cb4, SousaTrashBin 747eec1).
/// Other adapters retain the existing empty-TLAS fallback by default.
fn drop_unbuilt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| drop_unbuilt_for(
        larp_shader::emit::host_is_amd(),
        std::env::var("LARP_DROP_UNBUILT_RT").ok().as_deref(),
    ))
}

fn drop_unbuilt_for(amd: bool, asked: Option<&str>) -> bool {
    match asked.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "true") => true,
        Some("0" | "off" | "false") => false,
        _ => amd,
    }
}

#[test]
fn unbuilt_rt_guard_defaults_to_radeon_only() {
    assert!(drop_unbuilt_for(true, None));
    assert!(!drop_unbuilt_for(false, None));
    assert!(!drop_unbuilt_for(true, Some(" OFF ")));
    assert!(drop_unbuilt_for(false, Some("1")));
    assert!(!drop_unbuilt_for(false, Some("invalid")));
}

/// A dispatch of the program `hash` dropped by [`drop_unbuilt`]'s rule: said once per program.
fn dropped_unbuilt(hash: &str, title: u64, why: &str) {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.iter().any(|h| h == hash) {
        said.push(hash.to_owned());
        tracing::warn!(
            hash,
            title = format_args!("{title:#x}"),
            why,
            "host ray tracing: a dispatch over structures nothing has built is dropped (LARP_DROP_UNBUILT_RT=0 runs it)"
        );
    }
}

// ---- the prebuilt structures' buffers ----

/// The size of a [`Slab`]. Structures are ranges of it on 256 bytes, so a structure costs its
/// own bytes and not the 64 KiB a buffer of its own is placed on; one slab is one piece of a heap of
/// `crate::heaps` (made and released without the kernel's allocation). Not measured: the sizes
/// of the prebuilt structures alive (the report gives their bytes against the slabs').
const SLAB: u64 = 4 << 20;

/// A structure over this many bytes has a slab of its own, of its size: one over half a slab
/// would leave the rest of it to smaller ones only (as `crate::pieces` gives a piece over half
/// a large buffer a buffer of its own).
const SLAB_OWN: u64 = SLAB / 2;

/// A buffer of the layer's in the structures' state that prebuilt structures lie in, several to
/// it, each in a range on 256 bytes (D3D12's alignment of a structure's address) ([`Lease`]).
struct Slab {
    resource: ID3D12Resource,
    gpu: u64,
    len: u64,
    free: Runs,
    /// Bytes leased.
    used: u64,
}

/// The slabs by the order they were made in, which is the order a range is looked for in: the
/// oldest fill first, and the newest are the first to empty and go.
struct Slabs {
    by_id: BTreeMap<u64, Slab>,
    next: u64,
    /// Leases alive and their bytes, for the report.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    leases: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    leased: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Slabs {}

static SLABS: Mutex<Slabs> = Mutex::new(Slabs { by_id: BTreeMap::new(), next: 0, leases: 0, leased: 0 });

fn slabs() -> std::sync::MutexGuard<'static, Slabs> {
    SLABS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A structure's range of a [`Slab`]: its bytes are free again when its last holder drops it.
/// The holders are the structure and every top level built while the structure was alive
/// ([`Holds`]), with the lists that built or bound such a top level until their reset. So a
/// range is another structure's only once no top level that could name the first stands or is
/// in a list not yet run: when the title takes a resource's memory back relative to the last
/// top level that named its structure was not read in the title, so the layer does not rest on
/// it (the positions' copies are held the same way, [`Range`]).
///
/// A slab whose last range is given back leaves [`SLABS`] and its buffer is let go once the
/// submissions in flight have run (`crate::host::retire`).
struct Lease {
    slab: u64,
    at: u64,
    len: u64,
    resource: ID3D12Resource,
    /// The range's card address.
    gpu: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Lease {}

impl Lease {
    /// A range for a structure of `size` bytes: in the first slab with room, else in a new one;
    /// over [`SLAB_OWN`] bytes, a slab of its own. `None` when no buffer could be made (counted).
    fn take(size: u64) -> Option<Lease> {
        let len = size.max(1).next_multiple_of(256);
        let mut s = slabs();
        let found = if len > SLAB_OWN {
            None
        } else {
            s.by_id.iter_mut().find_map(|(&id, b)| b.free.take(len).map(|at| (id, at)))
        };
        let (id, at) = match found {
            Some(f) => f,
            None => {
                let whole = if len > SLAB_OWN { len } else { SLAB };
                let (resource, _) = structure_buffer(whole, "ray tracing prebuilt structures", false)?;
                crate::host::name(&resource, || "host ray tracing: prebuilt structures".into());
                // SAFETY: a live buffer.
                let gpu = unsafe { resource.GetGPUVirtualAddress() };
                let mut free = Runs::new(whole);
                let at = free.take(len)?;
                let id = s.next;
                s.next += 1;
                s.by_id.insert(id, Slab { resource, gpu, len: whole, free, used: 0 });
                C[C_SLABS_MADE].fetch_add(1, Ordering::Relaxed);
                (id, at)
            }
        };
        let b = s.by_id.get_mut(&id)?;
        b.used += len;
        let (resource, gpu) = (b.resource.clone(), b.gpu + at);
        s.leases += 1;
        s.leased += len;
        Some(Lease { slab: id, at, len, resource, gpu })
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let emptied = {
            let mut s = slabs();
            s.leases -= 1;
            s.leased -= self.len;
            match s.by_id.get_mut(&self.slab) {
                Some(b) => {
                    b.free.give(self.at, self.len);
                    b.used -= self.len;
                    if b.used == 0 { s.by_id.remove(&self.slab) } else { None }
                }
                None => None,
            }
        };
        if let Some(b) = emptied {
            C[C_SLABS_RELEASED].fetch_add(1, Ordering::Relaxed);
            crate::host::retire(b.resource);
        }
    }
}

/// The slabs now: (leases, their bytes, slabs, their bytes, slabs of one structure each).
#[cfg(feature = "diagnostics")]
fn slab_counts() -> (u64, u64, usize, u64, usize) {
    let s = slabs();
    let own = s.by_id.values().filter(|b| b.len != SLAB).count();
    (s.leases, s.leased, s.by_id.len(), s.by_id.values().map(|b| b.len).sum(), own)
}

// ---- the title's structure memory ----
//
// Lock order: the title's arena lock (taken inside its size and owns entries, `crate::bvh`)
// is never taken while a lock of this module is held; [`BLOCKS`] is taken alone, or before
// [`MAP`]'s ([`range_at`] lets it go first; [`freed`] takes them one after the other); the
// slabs' lock ([`SLABS`]) is held while a structure buffer is made, which takes no other lock
// of this module. A structure dropped under [`MAP`]'s lock gives its range back ([`SLABS`], the
// positions' pool): those are taken after [`MAP`]'s there and never before it. The reserved
// buffers' lock (`crate::sparse`) comes after every lock of this module: a span is taken or
// dropped under any of them or none (a record, a range, what a top level holds or a heap slot
// shows dropped under its lock; [`placed`] takes one with [`BLOCKS`] let go), and that module
// takes none of this one's.

/// A block of structure memory the title asked for (`xmem_alloc_wc_256_or_break`): a host
/// buffer in the structures' state, named by its card address ([`BLOCKS`]). It is a reserved
/// buffer ([`Sparse`], chunks of [`BLOCK_CHUNK`]) mapped where structures lie ([`placed`]):
/// the title sizes the arena's block for all it may hold and a top level's for its capacity,
/// not its instance count, and a structure in it is named by its address there. Where a
/// reserved buffer cannot be made the block is made whole.
struct Block {
    resource: ID3D12Resource,
    /// The reserved buffer it is; `None` for a block made whole.
    sparse: Option<Arc<Sparse>>,
    /// The size the title asked for.
    len: u64,
    /// The buffer's bytes (the size on D3D12's or a heap piece's step, or on a reserved
    /// buffer's chunk).
    width: u64,
    /// The title's arena lies over it (seen when a build or copy was given a range of it).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    arena: bool,
}

/// The blocks alive by card address, and the addresses of blocks the title's own function made
/// where no buffer could be made (title memory: no structure is built there, and their free is
/// the title's).
struct Blocks {
    by_gpu: BTreeMap<u64, Block>,
    title: BTreeSet<u64>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Blocks {}

static BLOCKS: Mutex<Blocks> = Mutex::new(Blocks { by_gpu: BTreeMap::new(), title: BTreeSet::new() });

fn blocks() -> std::sync::MutexGuard<'static, Blocks> {
    BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Buffers made one after another that met streamed memory's range, at most, before the
/// making is given up (a block or slab then has no buffer).
const ASIDE_MOST: usize = 16;

/// A device-local buffer of `size` bytes in the structures' state (`what` it is for, as
/// [`buffer`] logs it) whose card range does not meet the address range of streamed memory
/// (`crate::pager::meets_window`): one that does is kept aside until another is made, then
/// released (never named by anything, it goes at once), so that the next is not the same
/// range again. A structure in such a buffer is named by its card address, a prebuilt one by
/// its address in streamed memory: so no name is both, and the title's window test on a top
/// level's view address (`xmem_bvh_tlas_srv_init_q`, which rebases an address inside window
/// A) is never true. With `reserved`, a reserved buffer ([`Sparse`], chunks of
/// [`BLOCK_CHUNK`]; its card range is its whole size, and one set aside costs no memory) where
/// one can be made, else a whole one. `None` when no buffer could be made, or every one tried
/// met the range.
fn structure_buffer(size: u64, what: &'static str, reserved: bool) -> Option<(ID3D12Resource, Option<Arc<Sparse>>)> {
    const STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    let mut aside = Vec::new();
    loop {
        let sparse = if reserved { Sparse::new(size, BLOCK_CHUNK, STATE, Class::Structures) } else { None };
        let made = match sparse {
            Some(s) => {
                crate::host::note_buffer(what, s.resource(), size);
                (s.resource().clone(), Some(s))
            }
            None => {
                if reserved {
                    crate::sparse::whole(Class::Structures);
                }
                (buffer(size, STATE, what)?, None)
            }
        };
        // SAFETY: a live buffer.
        let (gpu, width) = unsafe { (made.0.GetGPUVirtualAddress(), made.0.GetDesc().Width) };
        if !crate::pager::meets_window(gpu, width) {
            return Some(made);
        }
        C[C_ASIDE].fetch_add(1, Ordering::Relaxed);
        if aside.len() >= ASIDE_MOST {
            tracing::warn!(
                tries = ASIDE_MOST + 1,
                size,
                "host ray tracing: every structure buffer made met streamed memory's address range; none is made"
            );
            return None;
        }
        aside.push(made);
    }
}

/// In place of `xmem_alloc_wc_256_or_break(size)`: a host buffer of `size` bytes in the
/// structures' state ([`structure_buffer`]), and its card address, the name the title uses for
/// the block from now on. The title's own function (`title`) makes it without host ray tracing
/// ([`ready`]), and where no buffer could be made: rather than a null the title breaks on,
/// title memory, in which every build is then refused as in no block of ours (counted, said
/// once), and whose free is the title's.
pub(crate) fn block(size: u64, title: impl FnOnce(u64) -> u64) -> u64 {
    if ready().is_none() {
        return title(size);
    }
    let Some((resource, sparse)) = structure_buffer(size, "ray tracing structure memory", true) else {
        C[C_BLOCKS_TITLE].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                size,
                "host ray tracing: no buffer for a block of the title's structure memory; the title's function makes it \
                 in title memory, and no structure is built in it"
            );
        });
        let at = title(size);
        if at != 0 {
            blocks().title.insert(at);
        }
        return at;
    };
    crate::host::name(&resource, || format!("host ray tracing: structure memory, {size} bytes"));
    // SAFETY: a live buffer.
    let (gpu, width) = unsafe { (resource.GetGPUVirtualAddress(), resource.GetDesc().Width) };
    blocks().by_gpu.insert(gpu, Block { resource, sparse, len: size, width, arena: false });
    C[C_BLOCKS_MADE].fetch_add(1, Ordering::Relaxed);
    tracing::trace!(at = format_args!("{gpu:#x}"), size, "host ray tracing: a block of the title's structure memory made");
    gpu
}

/// In place of `xmem_free_bvh(at)`: what the title gives back. True: the title's own function
/// runs after (it gives the address to the arena or the write-combined heap).
///
/// - A range the title's arena handed out (its owns entry, then its size entry not 0): the
///   record there ends, and the arena has the range back by the title's own free.
/// - A block of ours: the records in it end and its buffer is released once the submissions in
///   flight have run (`crate::host::retire`; a list or top level holding it keeps it until
///   then). The arena's block has the address of the first range the arena can hand out: the
///   arena's size entry tells them apart, 0 for its base when nothing is handed out there,
///   which is so whenever the title frees the block (at a re-creation after everything was
///   evicted, while the old arena is current; at the device's end, with the arena gone).
/// - A block the title's function made (no buffer): the title's.
/// - Anything else (no caller was found to pass one: a prebuilt entry's +0x20 is freed only
///   when the write-combined heap owns it, `xmem_bvh_deferred_free_list_flush_q`): counted,
///   its record (if any) ends, and the title's function does what it does with it.
///
/// Without host ray tracing nothing here was made, and the title's function runs.
pub(crate) fn freed(at: u64) -> bool {
    if at == 0 || made().is_none() {
        return true;
    }
    // The title's arena first: its entries take a lock of the title's.
    if crate::bvh::in_arena(at) && crate::bvh::handed_out(at) != 0 {
        end_at(at);
        arrays_end(at, 1);
        return true;
    }
    let (block, title) = {
        let mut b = blocks();
        match b.by_gpu.remove(&at) {
            Some(block) => (Some(block), false),
            None => (None, b.title.remove(&at)),
        }
    };
    if let Some(block) = block {
        let ended_here: Vec<(u64, Displaced)> = {
            let mut m = map();
            m.as_mut().map_or_else(Vec::new, |m| {
                let names: Vec<u64> = m.range(at..at + block.len).map(|(&a, _)| a).collect();
                names.into_iter().filter_map(|a| gone(m, a).map(|s| (a, s))).collect()
            })
        };
        for (name, s) in ended_here {
            ended(name, Some(s));
        }
        arrays_end(at, block.len);
        C[C_BLOCKS_RELEASED].fetch_add(1, Ordering::Relaxed);
        // (a reserved block's memory goes once no span of it is left either)
        crate::host::retire((block.resource, block.sparse));
        return false;
    }
    if !title {
        C[C_FREED_NEITHER].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                "host ray tracing: the title frees structure memory at an address that is neither a range its arena \
                 handed out nor a block; the title's function frees it (the first 8 are said)"
            );
        }
        end_at(at);
        arrays_end(at, 1);
    }
    true
}

/// The block a structure the title allocated at `dest` lies in, and the size of the range the
/// title gave it: the arena's size entry for an address in the arena's block (0 for one it did
/// not hand out), the block's size for a block's own address, else 0; with the block's
/// reserved buffer and `dest`'s offset in it. `None`: in no block of ours. Calls the arena's
/// entries, which take a lock of the title's: with no lock of the layer held.
#[allow(clippy::type_complexity)]
fn range_at(dest: u64) -> Option<(ID3D12Resource, u64, Option<(Arc<Sparse>, u64)>)> {
    let in_arena = crate::bvh::in_arena(dest);
    let handed = if in_arena { crate::bvh::handed_out(dest) } else { 0 };
    let mut b = blocks();
    let (&base, block) = b.by_gpu.range_mut(..=dest).next_back()?;
    if dest >= base + block.len {
        return None;
    }
    let range = if in_arena {
        block.arena = true;
        handed
    } else if dest == base {
        block.len
    } else {
        0
    };
    Some((block.resource.clone(), range, block.sparse.clone().map(|s| (s, dest - base))))
}

enum Placement {
    Block {
        resource: ID3D12Resource,
        span: Option<Arc<Span>>,
        // A committed arena block can contain many structures. Only the
        // title's allocation belongs to this one. A sparse span can be smaller.
        capacity: u64,
    },
    Slab,
}

fn needs_blas_slab(top: bool, range: u64, need: u64) -> bool {
    !top && range != 0 && need > range
}

/// Recheck the actual write after resolving an update against the current
/// structure map. A source can disappear or change between placement and
/// recording, even when the destination is in a committed block.
fn build_write_size(flags: u32, full: u64, standing: Option<u64>, capacity: u64) -> Option<u64> {
    let size = if flags & PERFORM_UPDATE != 0 { standing? } else { full };
    (size <= capacity).then_some(size)
}

#[cfg(test)]
#[test]
fn oversized_blas_uses_slab_only_for_a_valid_short_allocation() {
    // Copy and subsequent update in issue 158 use the same title address and size.
    assert!(needs_blas_slab(false, 39_168, 62_848));
    assert!(!needs_blas_slab(false, 62_848, 62_848));
    assert!(!needs_blas_slab(false, 0, 62_848));
    assert!(!needs_blas_slab(true, 39_168, 62_848));
}

/// Select backing for a valid title allocation. Reserved blocks need their tiles mapped
/// before recording. A BLAS can use a slab because TLAS instance translation resolves its
/// title address. A TLAS still needs to fit at its title address.
fn placed(dest: u64, need: u64, top: bool, what: &'static str) -> Option<Placement> {
    let refuse = |why: Option<usize>| {
        if let Some(why) = why {
            C[why].fetch_add(1, Ordering::Relaxed);
        }
        discard(dest);
        None
    };
    match range_at(dest) {
        None | Some((_, 0, _)) => refuse(Some(C_UNPLACED)),
        // TLAS instance translation already maps every BLAS name to its host GPU address.
        // Keep the title's valid allocation as the name and store oversized BLAS bytes in a slab.
        Some((_, range, _)) if needs_blas_slab(top, range, need) => Some(Placement::Slab),
        Some((_, range, _)) if need > range => {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{dest:#x}"),
                    host = need,
                    range,
                    what,
                    "host ray tracing: a structure's host size is larger than the range the title gave it; refused \
                     (the first 8 are said)"
                );
            }
            refuse(Some(C_LARGER))
        }
        Some((resource, capacity, None)) => Some(Placement::Block { resource, span: None, capacity }),
        Some((resource, _, Some((sparse, at)))) => match sparse.span(at, need) {
            Some(span) => Some(Placement::Block { resource, span: Some(Arc::new(span)), capacity: need }),
            None => refuse(None),
        },
    }
}

/// Streamed memory's range `[base, base + len)` was reserved (`crate::pager::open`): a
/// structure buffer made before it, whose card range meets it, is counted and said (none is
/// expected: the title makes its structure memory after its pager's).
pub(crate) fn window_opened(base: u64, len: u64) {
    let meets = |gpu: u64, width: u64| gpu < base + len && base < gpu + width;
    let blocks = blocks().by_gpu.iter().filter(|(g, b)| meets(**g, b.width)).count();
    let slabs = slabs().by_id.values().filter(|b| meets(b.gpu, b.len)).count();
    let n = (blocks + slabs) as u64;
    if n > 0 {
        MET_AT_OPEN.fetch_add(n, Ordering::Relaxed);
        tracing::warn!(
            n,
            "host ray tracing: structure buffers made before streamed memory's range was reserved meet it"
        );
    }
}

/// The blocks alive: (the arena's: blocks, bytes; the others': blocks, bytes).
#[cfg(feature = "diagnostics")]
fn block_counts() -> (u64, u64, u64, u64) {
    let b = blocks();
    let (arena, other): (Vec<&Block>, Vec<&Block>) = b.by_gpu.values().partition(|b| b.arena);
    let bytes = |v: &[&Block]| v.iter().map(|b| b.width).sum::<u64>();
    (arena.len() as u64, bytes(&arena), other.len() as u64, bytes(&other))
}

// ---- heap slots ----
//
// A descriptor can keep the same GPU VA through many builds. Publish its
// complete owner only at retirement, for first builds, rebuilds and copies.
// Adapted from VGLALALA/vodka-rdna 9cd83d07 and VODKA #1568.

#[derive(Clone)]
struct Shown {
    resource: ID3D12Resource,
    gpu: u64,
    // None for the process-lifetime empty TLAS.
    generation: Option<Arc<Generation>>,
}

/// The slots, by the title slot's handle: the title address of the top level its view names,
/// and what it shows (`None`: awaiting first initialization or a remake after eviction).
#[derive(Default)]
struct Slots {
    by_handle: HashMap<u64, (u64, Option<Shown>)>,
    /// By title address, the last generation published by a completed submission.
    built: HashMap<u64, Shown>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Slots {}

static HEAP_SLOTS: Mutex<Option<Slots>> = Mutex::new(None);

fn heap_slots() -> std::sync::MutexGuard<'static, Option<Slots>> {
    HEAP_SLOTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Changes of [`HEAP_SLOTS`]: bumped under its lock by every taker that may
/// change a slot ([`heap_slots_mut`]), so a snapshot taken under the lock
/// with the count read beside it stands while the count is unchanged.
static SLOTS_EPOCH: AtomicU64 = AtomicU64::new(0);

/// [`heap_slots`] for a change: the lock, with [`SLOTS_EPOCH`] bumped.
fn heap_slots_mut() -> std::sync::MutexGuard<'static, Option<Slots>> {
    let guard = heap_slots();
    SLOTS_EPOCH.fetch_add(1, Ordering::Relaxed);
    guard
}

/// Counts: remakes retired (at a build's submission), remakes run (when it finished), slots made
/// while the host side was not ready, dispatches of programs that read heap structures, those
/// dispatched while no slot showed a structure.
const H_RETIRED: usize = 0;
const H_RUN: usize = 1;
const H_UNREADY: usize = 2;
const H_DISPATCHES: usize = 3;
const H_NONE_SHOWN: usize = 4;
static H: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Makes the host slot at `at` for the title slot `handle`, which holds a structure view of the
/// top level at `title`: a structure view of the newest top level built there, else of our empty
/// one. What the slot keeps; `None` before [`Ready`] is made (the slot is made null, and made
/// again at the first bind of a program that reads it).
pub(crate) fn show(handle: u64, title: u64, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    let mut guard = heap_slots_mut();
    let s = guard.get_or_insert_with(Slots::default);
    let shown = s.built.get(&title).cloned().or_else(|| {
        made().map(|r| Shown {
            resource: r.empty.clone(),
            gpu: r.empty_gpu,
            generation: None,
        })
    });
    let Some(shown) = shown else {
        H[H_UNREADY].fetch_add(1, Ordering::Relaxed);
        let old = s.by_handle.insert(handle, (title, None));
        drop(guard);
        if let Some((_, Some(old))) = old {
            crate::host::retire(old);
        }
        return None;
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: shown.gpu },
        },
    };
    let host = host()?;
    // SAFETY: a slot of our heap; a structure view names no resource.
    unsafe { host.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at) };
    crate::shows::wrote(at, None, "as a structure's view");
    let resource = shown.resource.clone();
    // What it showed before goes once the submissions running now have finished.
    let old = s.by_handle.insert(handle, (title, Some(shown)));
    drop(guard);
    if let Some((_, Some(old))) = old {
        crate::host::retire(old);
    }
    Some(resource)
}

/// A single fenced publication path for a new descriptor and an in-place
/// ownership swap. Check both identities *before* touching any slot, with
/// MAP held until the entire swap has finished. Descriptor calls re-enter
/// show(), so they must happen after releasing both locks.
struct Remake {
    dest: u64,
    generation: Arc<Generation>,
    submission: u64,
}

impl Drop for Remake {
    fn drop(&mut self) {
        let mut old = Vec::new();
        let mut handles = Vec::new();
        {
            let mut map = map();
            let Some(v) = map.as_mut().and_then(|m| m.get_mut(&self.dest)) else { return };
            let g = &self.generation;
            if !v.publish(g, self.submission) {
                return;
            }
            let mut guard = heap_slots_mut();
            let slots = guard.get_or_insert_with(Slots::default);
            let shown = Shown { resource: g.resource.clone(), gpu: g.gpu, generation: Some(g.clone()) };
            for (&h, (title, now)) in &mut slots.by_handle {
                if *title != self.dest {
                    continue;
                }
                if now.as_ref().is_some_and(|s| s.gpu == g.gpu) {
                    old.extend(now.replace(shown.clone()));
                } else {
                    handles.push((h, *title));
                }
            }
            old.extend(slots.built.insert(self.dest, shown));
        }
        H[H_RUN].fetch_add(1, Ordering::Relaxed);
        if !old.is_empty() {
            crate::host::retire(old);
        }
        refresh_handles(handles);
    }
}

/// Only touch handles that still name this title. A title rewrite can race
/// the descriptor lookup, so revalidate the registry before removing a slot.
fn refresh_handles(handles: Vec<(u64, u64)>) {
    let mut stale = Vec::new();
    for (h, title) in handles {
        if crate::descriptor::structure_view_at(h) == Some(title) {
            crate::descriptor::remake(h, crate::descriptor::host::By::Write);
        } else {
            stale.push((h, title));
        }
    }
    remove_stale(&stale);
}

fn remove_stale(stale: &[(u64, u64)]) {
    if stale.is_empty() {
        return;
    }
    let mut old = Vec::new();
    if let Some(s) = heap_slots_mut().as_mut() {
        for &(h, title) in stale {
            if s.by_handle.get(&h).is_some_and(|(t, _)| *t == title)
                && let Some((_, Some(shown))) = s.by_handle.remove(&h)
            {
                old.push(shown);
            }
        }
    }
    if !old.is_empty() {
        crate::host::retire(old);
    }
}

/// What a heap slot shows, as a dispatch keeps it: its generation (which owns the resource),
/// or the resource alone (the process-lifetime empty top level).
enum SlotNow {
    Generation(Arc<Generation>),
    Resource(ID3D12Resource),
}

/// A heap slot as [`heap_structures`] reads it once under [`HEAP_SLOTS`].
struct SlotSeen {
    handle: u64,
    title: u64,
    now: Option<SlotNow>,
}

/// A dispatch's read of [`HEAP_SLOTS`].
type SlotsSeen = smallvec::SmallVec<[SlotSeen; 16]>;

/// What every slot of `slots` shows now (the caller holds [`HEAP_SLOTS`]).
fn read_slots(slots: Option<&Slots>) -> SlotsSeen {
    slots
        .map(|s| {
            s.by_handle
                .iter()
                .map(|(&handle, (title, now))| SlotSeen {
                    handle,
                    title: *title,
                    now: now.as_ref().map(|n| match &n.generation {
                        Some(g) => SlotNow::Generation(g.clone()),
                        None => SlotNow::Resource(n.resource.clone()),
                    }),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The slots, read under one lock of [`HEAP_SLOTS`], with [`SLOTS_EPOCH`] then.
fn slots_snapshot() -> (SlotsSeen, u64) {
    let guard = heap_slots();
    let epoch = SLOTS_EPOCH.load(Ordering::Relaxed);
    (read_slots(guard.as_ref()), epoch)
}

/// The final pass of [`heap_structures`]: under MAP (read) and then [`HEAP_SLOTS`], each once,
/// `slots` (read at `epoch`) is read again if a slot changed since ([`SLOTS_EPOCH`] moved: a
/// concurrent [`show`] installed or retargeted one, a remake published), so what the dispatch
/// keeps and the titles whose readers it keeps are the registry's as this pass sees it; then
/// every distinct title's readers ([`readers_into`]) are appended to `held`. What the slots
/// showed before a read again is returned, to be dropped by the caller with no lock held.
fn slot_owners(
    slots: &mut SlotsSeen,
    epoch: u64,
    held: &mut smallvec::SmallVec<[Arc<Generation>; 16]>,
) -> SlotsSeen {
    let guard = map_read();
    let heap = heap_slots();
    let retired = if SLOTS_EPOCH.load(Ordering::Relaxed) == epoch {
        SlotsSeen::new()
    } else {
        std::mem::replace(slots, read_slots(heap.as_ref()))
    };
    if let Some(m) = guard.as_ref() {
        let mut titles = Titles::default();
        for slot in slots.iter() {
            titles.insert(slot.title);
        }
        let built = heap.as_ref().map(|h| &h.built);
        for title in titles.iter() {
            if let Some(s) = m.get(&title).filter(|s| s.top) {
                let g = built.and_then(|b| b.get(&title)).and_then(|shown| shown.generation.as_ref());
                readers_into(s, g, held);
            }
        }
    }
    retired
}

/// At a bind of a program that picks structures from the view heap (`shader_replace`, a
/// `.views` file's `heap` line) on `list`: the slots made before the host side was ready are
/// made, and the list keeps what every slot shows and the structure at its title address now
/// (an in-place rebuild changes what a top level holds). False before [`Ready`] is made: the
/// dispatch is dropped (counted for `hash`).
pub(crate) fn heap_structures(list: &HostList, hash: &str) -> bool {
    if made().is_none() {
        count(hash, P_DROPPED);
        return false;
    }
    list.note_rt_read();
    H[H_DISPATCHES].fetch_add(1, Ordering::Relaxed);
    // One lock for the slots: what each shows, and the epoch it was read at.
    let (mut slots, mut epoch) = slots_snapshot();
    // A slot the title wrote with another view since is let go of here. The title writes
    // its descriptor records in its own memory (and copies them whole), so this is asked of
    // the records on every dispatch: no write of theirs reaches this module.
    let mut stale: smallvec::SmallVec<[(u64, u64); 4]> = smallvec::SmallVec::new();
    let mut unmade: Vec<(u64, u64)> = Vec::new();
    for slot in &slots {
        if crate::descriptor::structure_view_at(slot.handle) != Some(slot.title) {
            stale.push((slot.handle, slot.title));
        } else if slot.now.is_none() {
            unmade.push((slot.handle, slot.title));
        }
    }
    if !stale.is_empty() || !unmade.is_empty() {
        // The cold path: slots let go of or made again, then read again if
        // anything changed them since the snapshot.
        remove_stale(&stale);
        if !unmade.is_empty() {
            refresh_handles(unmade);
        }
        if SLOTS_EPOCH.load(Ordering::Relaxed) != epoch {
            (slots, epoch) = slots_snapshot();
        }
    }
    // MAP once, then HEAP_SLOTS once: the slots checked against the epoch
    // again (on every path), and every distinct title's readers. What they
    // give is kept, and what a read again replaced dropped, after both are
    // let go of.
    let mut held: smallvec::SmallVec<[Arc<Generation>; 16]> = smallvec::SmallVec::new();
    let retired = slot_owners(&mut slots, epoch, &mut held);
    drop(retired);
    let shown = slots.iter().filter(|slot| slot.now.is_some()).count();
    for slot in slots {
        match slot.now {
            Some(SlotNow::Generation(g)) => keep_generation(list, g),
            Some(SlotNow::Resource(r)) => list.keep(&r),
            None => {}
        }
    }
    for g in held {
        keep_generation(list, g);
    }
    if shown == 0 {
        H[H_NONE_SHOWN].fetch_add(1, Ordering::Relaxed);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                hash,
                "host ray tracing: a program that picks structures from the view heap is dispatched while no heap slot \
                 shows a structure: a slot its records name holds no structure view of the layer's"
            );
        });
    }
    true
}

/// The slots showing a host top level and the empty one, and the [`H`] counts.
#[cfg(feature = "diagnostics")]
fn heap_counts() -> [u64; 7] {
    let (mut host, mut empty) = (0u64, 0u64);
    let empty_gpu = made().map(|r| r.empty_gpu);
    if let Some(s) = heap_slots().as_ref() {
        for (_, now) in s.by_handle.values() {
            match now {
                Some(n) if Some(n.gpu) == empty_gpu => empty += 1,
                Some(_) => host += 1,
                None => {}
            }
        }
    }
    let h = |i: usize| H[i].load(Ordering::Relaxed);
    [host, empty, h(H_RETIRED), h(H_RUN), h(H_UNREADY), h(H_DISPATCHES), h(H_NONE_SHOWN)]
}

/// The pool's address ([`SLOT_POOL`]); `None` before [`Ready`] is made.
pub(crate) fn pool() -> Option<u64> {
    Some(made()?.copies.gpu)
}

/// The host address of the sites' counters (`larp_shader::emit::sites::SLOT_RT_COUNTS`).
pub(crate) fn counters() -> Option<u64> {
    made().map(|r| r.counts_gpu)
}

/// A listed program bound with its walks (its translation without queries).
pub(crate) fn walks_bound(hash: &str) {
    count(hash, P_WALKS_BOUND);
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.iter().any(|h| h == hash) {
        said.push(hash.to_owned());
        tracing::warn!(hash, "host ray tracing: a program with query sites runs with its walks (its translation says why)");
    }
}

/// A program that reads title memory by address and traces no host structure is bound for a
/// dispatch: one of the title's programs with a node test that is neither in the site table
/// nor replaced, whose walks read title memory where nothing
/// builds a structure. The first of each program is said once; diagnostics builds count the
/// dispatches by program for the report.
///
/// False: the dispatch is dropped ([`drop_unbuilt`]). Its walks read node memory that no
/// build ever writes in the console's layout (the host builds its own structures, and under
/// `LARP_RT=off` nothing builds at all), and on AMD such a walk can run without end: the
/// device removed 0x887A0006 in 6d7fe7745ab9c6d8 (RaytraceVBuffer_..._WithFar) right after
/// this program was said (2026-12-12). Its effect is lost either way: what it would have
/// traced is not there.
pub(crate) fn walks_unbuilt(hash: &str) -> bool {
    let run = !drop_unbuilt();
    if !run {
        dropped_unbuilt(hash, 0, "its walks of the console's structures, which nothing builds");
    } else {
        static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.iter().any(|h| h == hash) {
            said.push(hash.to_owned());
            tracing::warn!(
                hash,
                "host ray tracing: a program runs with its walks of the console's structures, which nothing builds"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let mut u = UNBUILT.lock().unwrap_or_else(|e| e.into_inner());
        match u.iter_mut().find(|e| e.0 == hash) {
            Some(e) => e.1 += 1,
            None => u.push((hash.to_owned(), 1)),
        }
    }
    run
}

/// [`walks_unbuilt`]'s dispatches since the last report: program, count.
#[cfg(feature = "diagnostics")]
static UNBUILT: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

// ---- the hooks ----

/// Reads a `T` of title memory (VEH-guarded in-place copy first to avoid
/// `ReadProcessMemory` kernel transitions in hot RT build jobs).
#[inline]
fn read<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes; `copy_known` is VEH-guarded.
    if crate::safecopy::copy_known(at as *const u8, (&raw mut v).cast::<u8>(), size_of::<T>()) {
        return Some(v);
    }
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_into(at as *const u8, bytes).then_some(v)
}

/// One structure of a call, as the host builds it.
struct Job {
    dest: u64,
    top: bool,
    flags: u32,
    count: u32,
    /// Bottom level: the geometry descriptions (host addresses).
    geometries: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    /// Bottom level: packed index buffers to decode (geometry, source, triangles, corner swap, ib bytes).
    decodes: Vec<(usize, (u64, u64), u32, bool, u32)>,
    /// Bottom level: quantised positions (vertex format 16) to decode (geometry, source of the
    /// header and vertices, vertices, stride).
    positions: Vec<(usize, (u64, u64), u32, u32)>,
    /// Bottom level: each geometry's 3x4 transform (geometry, title address, its 48 bytes as
    /// read at the call), put in the list's upload memory where the build reads it
    /// ([`place_transforms`]). The title writes a transform only where it makes the record
    /// that holds it (`rt_MakeBvhRecord_Prebuild`, `rt_make_blob_bvh_record`,
    /// `rt_bvh_record_copy`), before it hands the record to the call, in memory of the
    /// coherent heap no object holds; nothing on the GPU but the builder reads it.
    transforms: Vec<(usize, u64, [u32; 12])>,
    /// Top level: the title's instance array (host address, its bias from 16 bytes).
    instances: Option<(u64, u32)>,
    /// Top level: its instance array's range ([`instance_array`]).
    array: Option<Arc<Range>>,
    /// The host's sizes of the structure, built in full ([`size_job`]).
    info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    /// The same layout signature is used at placement and when recording.
    geom_sig: u64,
    /// Rehydrates and oversized bottom levels use a slab. Other builds
    /// retain the exact range checked by [`placed`] until recording.
    placement: Placement,
    /// A build's: its range of the title's scratch buffer, the host address and the bytes
    /// ([`title_scratch`]). `None` for a rehydrate's: the title gives a rehydrate no scratch,
    /// and the layer's own is used.
    scratch: Option<(u64, u64)>,
    /// Where the title asks for the structure's compacted size (its post-build
    /// descriptions' destinations).
    posts: Vec<u64>,
    /// Top level: the title's instance descriptions as read at the call, for the report.
    #[cfg(feature = "diagnostics")]
    described: Vec<[u32; 16]>,
    /// Bottom level: where each geometry's triangles are in title memory, for the report.
    #[cfg(feature = "diagnostics")]
    sources: Vec<Source>,
}

/// In place of the DLL's `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`:
/// the title's asks for compacted sizes (the descriptions' post-build information) are
/// answered from the host structures.
///
/// Each structure is built at its destination, in the block of the title's structure memory
/// it lies in, when its host size fits the range the title gave it ([`placed`], decided here,
/// where no lock of the layer is held: the arena's entries take a lock of the title's), with
/// the scratch the title gave it ([`title_scratch`]).
pub(crate) fn built(list: usize, count: u32, descs: *const u8) {
    let count = u64::from(count.min(4096));
    if off() {
        ready();
        answer_off(list, count, descs as u64);
        return;
    }
    let Some(ready) = ready() else { return };
    C[C_CALL_BUILDS].fetch_add(1, Ordering::Relaxed);
    // Every description's scratch address (+0x28): each build's range ends where the next of
    // the call begins.
    let scratches: Vec<u64> = (0..count).map(|i| read::<u64>(descs as u64 + i * 80 + 0x28).unwrap_or(0)).collect();
    let ordered_scratches = ordered_scratch_addresses(&scratches);
    let list_id = crate::list::recording_id(list as crate::object::This);
    let amd = larp_shader::emit::host_is_amd();
    let mut jobs = Vec::new();
    for i in 0..count {
        let d = descs as u64 + i * 80;
        let Some(dest) = read::<u64>(d).filter(|&a| a != 0) else { continue };
        let posts = post_asks(d);
        if let Some(mut job) = job(dest, d + 8) {
            job.posts = posts;
            size_job(ready, &mut job);
            // An update writes where its source stands and needs the source's bytes (D3D12: "the
            // memory requirement for the output acceleration structure is the same as in the
            // input"), not a full build's: the title updates a compacted structure in the range
            // it allocated at the compacted size. An update with no structure to update is made
            // a full build ([`record_jobs`]) and needs a full build's.
            // Only refit against a structure ordered before this recording (`for_list`) with
            // no foreign unsubmitted writer that could execute out of order or be cancelled.
            let standing = if job.flags & PERFORM_UPDATE != 0 {
                let m = map_read();
                m.as_ref().and_then(|m| m.get(&dest)).and_then(|versions| {
                    if versions.has_foreign_pending(list_id) {
                        return None;
                    }
                    let s = versions.for_list(list_id)?;
                    let flags = resolved_build_flags(job.flags, Some(s.update_source()), job.top, job.geom_sig, amd);
                    (flags & PERFORM_UPDATE != 0).then_some(s.size)
                })
            } else {
                None
            };
            let (need, what) = match standing {
                Some(size) => (size, "an update"),
                None if job.flags & PERFORM_UPDATE != 0 => (job.info.ResultDataMaxSizeInBytes, "a rebuilt structure"),
                None => (job.info.ResultDataMaxSizeInBytes, "a build"),
            };
            let scratch_need = job.scratch_size(standing.is_some());
            let Some(scratch) = title_scratch(scratches[i as usize], &ordered_scratches, scratch_need) else { continue };
            let Some(placement) = placed(dest, need, job.top, what) else { continue };
            job.placement = placement;
            job.scratch = Some(scratch);
            jobs.push(job);
        }
    }
    record(list, jobs, false);
}

impl Job {
    fn scratch_size(&self, updating: bool) -> u64 {
        if updating { self.info.UpdateScratchDataSizeInBytes } else { self.info.ScratchDataSizeInBytes }
    }
}

/// Reject only this build, before changing any standing structure or instance array.
/// A refit promoted to a full build must pass this check again with the full size.
fn checked_title_scratch(gpu: u64, range: u64, need: u64) -> Option<(u64, u64)> {
    let why = if gpu == 0 {
        C_SCRATCH_NONE
    } else if !gpu.is_multiple_of(256) {
        C_SCRATCH_UNALIGNED
    } else if range < need {
        C_SCRATCH_SHORT
    } else {
        return Some((gpu, range));
    };
    C[why].fetch_add(1, Ordering::Relaxed);
    None
}

/// The scratch the title gave the build: its address `at` in the
/// title's scratch buffer (`rt_BuildBvhBatch_dup` hands each build of a batch the next range
/// of it, on 256 bytes, of the size its prebuild returned, the host's), as the host address
/// of the buffer's copy, and the bytes to the next build's range in the same call (`all`, the
/// sorted scratch addresses) or to the buffer's end. The title's buffer is memory the card
/// owns (`gbuf_new_rw_transient`: the alias pool or the write-combined heap), whose copy is a
/// buffer in the card's memory with unordered access that nothing copies in or out
/// (`crate::shadow`, `owned_copy`), kept by the list it is used on; between batches that
/// reuse the buffer the title puts an unordered access barrier, as on the console. Refused,
/// counted, when missing, unowned, misaligned or too short.
fn title_scratch(at: u64, all: &[u64], need: u64) -> Option<(u64, u64)> {
    if at == 0 {
        C[C_SCRATCH_NONE].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let Some(copy) = crate::shadow::find(at, 1).filter(|c| c.owned()) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                "host ray tracing: a build's scratch is not in memory the card owns; refused"
            );
        });
        C[C_SCRATCH_NOT_OWNED].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let left = copy.left(at);
    let range = scratch_range(all, at, left);
    let scratch = checked_title_scratch(copy.gpu(at), range, need)?;
    COPIES.with(|c| c.borrow_mut().push((copy, at, range)));
    Some(scratch)
}

fn ordered_scratch_addresses(addresses: &[u64]) -> std::borrow::Cow<'_, [u64]> {
    if addresses.is_sorted() {
        return std::borrow::Cow::Borrowed(addresses);
    }
    let mut sorted = addresses.to_vec();
    sorted.sort_unstable();
    std::borrow::Cow::Owned(sorted)
}

fn scratch_range(sorted: &[u64], at: u64, left: u64) -> u64 {
    let after = sorted.partition_point(|&address| address <= at);
    sorted.get(after).map_or(left, |&next| (next - at).min(left))
}

/// The compacted-size asks of the 80-byte build description at `d`: its post-build
/// descriptions (count at +0x30, pointer at +0x38; each D3D12's 16 bytes, the destination
/// then the info type). Asks of another type are counted and not answered (the first of each
/// type said once).
fn post_asks(d: u64) -> Vec<u64> {
    let (Some(n), Some(at)) = (read::<u32>(d + 0x30), read::<u64>(d + 0x38)) else { return Vec::new() };
    let mut asks = Vec::new();
    for p in 0..u64::from(n.min(16)) {
        let (Some(dest), Some(kind)) = (read::<u64>(at + p * 16), read::<u32>(at + p * 16 + 8)) else { continue };
        if dest == 0 {
            continue;
        }
        if kind == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE.0 as u32 {
            C[C_POST_ASKED].fetch_add(1, Ordering::Relaxed);
            asks.push(dest);
            continue;
        }
        C[C_POST_OTHER_TYPE].fetch_add(1, Ordering::Relaxed);
        static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&kind) {
            said.push(kind);
            tracing::warn!(
                kind,
                dest = format_args!("{dest:#x}"),
                "host ray tracing: the title asks for post-build information of a type other \
                 than the compacted size; not answered"
            );
        }
    }
    asks
}

/// Answers compacted-size requests on the same submission without recording a BVH build.
fn answer_off(list: usize, count: u64, descs: u64) {
    let asks: Vec<_> = (0..count)
        .map(|i| descs + i * 80)
        .filter(|&d| read::<u64>(d).is_some_and(|dest| dest != 0))
        .flat_map(post_asks)
        .collect();
    if asks.is_empty() {
        return;
    }
    let done = crate::list::with_recording(list as crate::object::This, |l, _| {
        for dest in asks {
            if crate::pieces::holds(dest, 8) {
                crate::pieces::refused(crate::pieces::Refused::PostBuild, dest, 8);
                continue;
            }
            if !crate::regions::owned(dest as usize, 8) {
                C[C_POST_NO_COPY].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            crate::bufobj::destination(dest as usize, 8);
            l.defer_write(dest as *mut u8, crate::queue::Written::Value(OFF_SIZE), 8);
            OFF_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).insert(dest);
            C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
        }
    });
    if done.is_none() {
        C[C_NO_LIST].fetch_add(1, Ordering::Relaxed);
    }
}

/// In place of the DLL's `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs,
/// cpu)`: full builds from the descriptions' inputs. Diagnostics builds also count the opaque
/// bits of the dehydrated leaves against the geometries' flags ([`leaf_flags`]).
pub(crate) fn rehydrated(list: usize, count: u32, descs: *const u8, cpu: *const u64) {
    if off() {
        ready();
        return;
    }
    let Some(ready) = ready() else { return };
    C[C_CALL_REHYDRATES].fetch_add(1, Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = cpu;
    let mut jobs = Vec::new();
    // (the description's index, its address, its destination)
    let dests: Vec<(u64, u64, u64)> = (0..u64::from(count.min(4096)))
        .filter_map(|i| {
            let d = descs as u64 + i * 48;
            read::<u64>(d).filter(|&a| a != 0).map(|dest| (i, d, dest))
        })
        .collect();
    // A rehydrate where a structure stands: the title rehydrates a blob again while its
    // resource is loaded (or names one where its memory was not seen taken back).
    let over = map_read().as_ref().map_or(0, |m| dests.iter().filter(|e| m.contains_key(&e.2)).count());
    C[C_REHYDRATE_OVER].fetch_add(over as u64, Ordering::Relaxed);
    for (i, d, dest) in dests {
        #[cfg(not(feature = "diagnostics"))]
        let _ = i;
        if let Some(mut job) = job(dest, d + 8) {
            job.flags &= !PERFORM_UPDATE;
            size_job(ready, &mut job);
            #[cfg(feature = "diagnostics")]
            leaf_flags(&job, d, cpu as u64, i);
            jobs.push(job);
        }
    }
    record(list, jobs, true);
}

/// In place of the DLL's `CopyRaytracingAccelerationStructure(list, dest, source, mode)`: a
/// copy in the compacting mode (D3D12's, 1) of a source built with `ALLOW_COMPACTION` whose
/// compacted size is final after the producer has retired compacts to that size unless
/// [`RtHost::keep_whole`] applies. Any other copy is a clone, counted by why.
/// The copy is made at its destination, in its block, when
/// its size fits the range the title gave it ([`placed`]).
pub(crate) fn copied(list: usize, dest: u64, source: u64, mode: u32) {
    if off() {
        ready();
        return;
    }
    let Some(ready) = ready() else { return };
    const COMPACT: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT.0 as u32;
    const CLONE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE.0 as u32;
    C[C_CALL_COPIES].fetch_add(1, Ordering::Relaxed);
    // All DXR copies need disjoint ranges. Do not evict a self-copy source.
    if dest == source {
        return;
    }
    if mode != COMPACT && mode != CLONE {
        C[C_COPY_OTHER_MODE].fetch_add(1, Ordering::Relaxed);
        static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&mode) {
            said.push(mode);
            tracing::warn!(
                mode,
                "host ray tracing: a structure copy of a mode other than clone and compact; made as a clone"
            );
        }
    }
    // Size against a retained generation, then guarantee its execution order
    // under MAP and COPY_ACCESS before encoding either native copy.
    // Never hold MAP over the title's arena entries ([`placed`]).
    let sized = map_read().as_ref().and_then(|m| m.get(&source)).map(|versions| {
        let from = versions.latest().unwrap().clone();
        let access = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        let keep_whole = ready.rt_host.keep_whole(from.updatable);
        let plan = copy_plan(
            versions,
            access.get(&source),
            from.size,
            mode == COMPACT && from.compactable,
            keep_whole,
            Structure::compacted_size,
        );
        if mode == COMPACT && plan.compact.is_none() {
            let why = if !from.compactable {
                C_COMPACT_UNFLAGGED
            } else if keep_whole {
                C_COMPACT_WHOLE
            } else {
                C_COMPACT_UNREAD
            };
            C[why].fetch_add(1, Ordering::Relaxed);
        }
        (plan, from)
    });
    let Some((CopyPlan { compact, size, keep_query }, from)) = sized else {
        C[C_COPY_WITHOUT].fetch_add(1, Ordering::Relaxed);
        discard(dest);
        return;
    };
    // At the destination, in its block, when it fits the range the title gave it.
    let Some(placement) = placed(dest, size, from.top, if compact.is_some() { "a compaction copy" } else { "a copy" }) else {
        return;
    };
    let (resource, gpu, span, lease) = match placement {
        Placement::Block { resource, span, .. } => (resource, dest, span, None),
        Placement::Slab => {
            let Some(lease) = Lease::take(size).map(Arc::new) else {
                discard(dest);
                return;
            };
            (lease.resource.clone(), lease.gpu, None, Some(lease))
        }
    };
    if !disjoint_copy(from.gpu, from.size, gpu, size) {
        return;
    }
    let list_id = crate::list::recording_id(list as crate::object::This);
    let (previous, foreign_pending) = current_for_list(dest, list_id);
    // A copied TLAS and its later in-place builds must use the same pool
    // address, including when the first consumer was recorded before a refit.
    // Never reuse a position range when another unsubmitted list is writing `dest`.
    let range = from.range.as_ref().and_then(|f| {
        if from.top {
            instance_array(dest, f.len)
        } else {
            (!foreign_pending)
                .then(|| previous.as_ref().filter(|s| !s.top).and_then(|s| s.range.clone()).filter(|r| r.len >= f.len))
                .flatten()
                .or_else(|| allocate(f.len, f.triangles, false))
        }
    });
    if from.top && from.range.is_some() && range.is_none() {
        discard_previous(dest, previous.as_ref());
        return;
    }
    let done = crate::list::with_recording(list as crate::object::This, |l, state| {
        let Ok(l4) = l.list.cast::<ID3D12GraphicsCommandList4>() else {
            discard_previous(dest, previous.as_ref());
            return;
        };
        let (from_gpu, top, holds) = (from.gpu, from.top, from.holds.clone());
        let (build_flags, geom_sig) = (from.build_flags, from.geom_sig);
        // A compacted structure takes updates as its source did (D3D12 keeps in it what an
        // update needs while ALLOW_UPDATE is set, and an update's output needs its input's
        // bytes: the title updates it in place, in the range of the compacted size) and is not
        // compacted again. A clone keeps the flags, but only stable size queries.
        let (updatable, compactable, compacted, updated) = match compact {
            Some(_) => (from.updatable, false, None, None),
            None if keep_query => (from.updatable, from.compactable, from.compacted.clone(), from.updated.clone()),
            None => (from.updatable, from.compactable, None, None),
        };
        let from_resource = from.resource.clone();
        let from_range = from.range.clone();
        let mut recording = Recordings::default();
        let mut access = ListAccess::new(l.id());
        {
            let mut guard = map();
            let Some(m) = guard.as_mut() else { return };
            // Same VA, flags and size are insufficient after free/reuse. Keep
            // the source generation used for sizing, including all BLAS holds.
            if m.get(&dest).and_then(|s| s.for_list(l.id())).map(|g| g.build) != previous.as_ref().map(|s| s.build) {
                return;
            }
            let Some(src) = m.get(&source).filter(|s| s.build == from.build) else {
                C[C_COPY_WITHOUT].fetch_add(1, Ordering::Relaxed);
                drop(guard);
                discard_previous(dest, previous.as_ref());
                return;
            };
            if compact.is_some() && src.compacted_size() != compact {
                drop(guard);
                discard_previous(dest, previous.as_ref());
                return;
            }
            if !access.copy(source, src, dest) {
                C[C_COPY_WITHOUT].fetch_add(1, Ordering::Relaxed);
                return;
            }
            recording.prior.push(from.clone());
            recording.put(m, dest, access.list, Structure {
                resource: resource.clone(),
                gpu,
                size,
                lease,
                span,
                top,
                updatable,
                build_flags,
                geom_sig,
                holds,
                range: range.clone(),
                ranges: from.ranges.clone(),
                compactable,
                compacted,
                refitted: from.refitted,
                updated,
            });
        }
        l.hold(Box::new(access));
        let how = if compact.is_some() {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE
        };
        // Scoped UAV barriers for CopyRaytracingAccelerationStructure + optional pool copy
        // so unrelated graphics/compute UAVs are not serialized across the GPU: always
        // `from`, `dest` when distinct from `from` (ordering against prior reads/writes
        // to a reused destination buffer on the same list), and `pool` when the positions
        // copy dispatch runs (RAW/WAR on `ready.copies._pool`).
        let copy_positions = from_range.is_some() && range.is_some();
        let (pre_targets, pre_len) = pre_copy_uav_targets(
            &from_resource,
            &resource,
            copy_positions.then_some(&ready.copies._pool),
        );
        let pre_barriers = pre_targets.map(pool_uav_barrier);
        // SAFETY: an open list; both structures (and the process-lifetime positions pool)
        // live while the list holds them.
        l.note_rt_write();
        unsafe {
            l4.ResourceBarrier(&pre_barriers[..pre_len]);
            l4.CopyRaytracingAccelerationStructure(gpu, from_gpu, how);
        }
        if let (Some(f), Some(r)) = (&from_range, &range) {
            if ready.rt_host.order_position_copies(true) {
                // Separate RTAS copy from the following positions-pool compute
                // dispatch on NVIDIA/vkd3d-proton (#6204).
                // SAFETY: an open list.
                unsafe { l4.ResourceBarrier(&[uav_barrier()]) };
            }
            let copies = &ready.copies;
            copies.copy.bind(l);
            let quads = (f.len / 16) as u32;
            let groups = quads.div_ceil(64).clamp(1, MOST_GROUPS);
            // SAFETY: an open list; the pool lives as long as the process, both ranges while
            // the list holds them.
            unsafe {
                let constants = [f.at as u32, r.at as u32, quads, groups * 64];
                l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                l.list.SetComputeRootUnorderedAccessView(1, copies.gpu);
                l.list.Dispatch(groups, 1, 1);
            }
            l.hold(Box::new([f.clone(), r.clone()]));
            state.host_compute_lost();
            POS[X_COPIED].fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: an open list; targeted UAV barriers on the written AS (and positions pool if copied).
        unsafe {
            if copy_positions {
                l4.ResourceBarrier(&[pool_uav_barrier(&resource), pool_uav_barrier(&ready.copies._pool)]);
            } else {
                l4.ResourceBarrier(&[pool_uav_barrier(&resource)]);
            }
        }
        recording.attach(l);
        if let Some(n) = compact {
            C[C_COMPACTED].fetch_add(1, Ordering::Relaxed);
            C[C_COMPACTED_FROM].fetch_add(from.size, Ordering::Relaxed);
            C[C_COMPACTED_TO].fetch_add(n, Ordering::Relaxed);
        }
        C[C_COPIES].fetch_add(1, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        if top {
            with(&TOPS, |m| {
                if let Some(d) = m.get(&source).cloned() {
                    m.insert(dest, d);
                }
            });
        } else {
            with(&MADE, |m| {
                let geometries = m.get(&source).map(|f| f.geometries.clone()).unwrap_or_default();
                m.insert(dest, Made { how: format!("copied from {source:#x}"), geometries });
            });
        }
    });
    if done.is_none() {
        C[C_NO_LIST].fetch_add(1, Ordering::Relaxed);
    }
}

/// The host form of the D3D12 inputs at `inputs` (type, flags, count, layout, pointer) for a
/// structure at `dest`; `None` (the structure loses any host structure it had) when refused.
fn job(dest: u64, inputs: u64) -> Option<Job> {
    let refuse = |r: Refusal| -> Option<Job> {
        r.count();
        discard(dest);
        None
    };
    let Header { top, flags, count, descs: at } = match header(inputs) {
        Ok(h) => h,
        Err(r) => return refuse(r),
    };
    let mut job = Job {
        dest,
        top,
        flags,
        count,
        geometries: Vec::new(),
        decodes: Vec::new(),
        positions: Vec::new(),
        transforms: Vec::new(),
        instances: None,
        array: None,
        info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default(),
        geom_sig: 0,
        placement: Placement::Slab,
        scratch: None,
        posts: Vec::new(),
        #[cfg(feature = "diagnostics")]
        described: Vec::new(),
        #[cfg(feature = "diagnostics")]
        sources: Vec::new(),
    };
    if count == 0 {
        return Some(job);
    }
    if top {
        // 64-byte instance descriptions in title memory.
        let len = u64::from(count) * 64;
        let Some(copy) = crate::shadow::find(at, len).filter(|c| c.left(at) >= len) else {
            return refuse(Refusal::NoCopy);
        };
        let gpu = copy.gpu(at);
        if gpu % 4 != 0 {
            return refuse(Refusal::Alignment);
        }
        job.instances = Some((gpu, (gpu & 15) as u32));
        #[cfg(feature = "diagnostics")]
        {
            let mut d = vec![[0u32; 16]; count.min(1 << 16) as usize];
            // SAFETY: plain data of that many bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<u8>(), d.len() * 64) };
            // Title memory holds the descriptions as the CPU wrote them, which is
            // what the build reads, also when the ring member is a buffer the GPU
            // owns (its shader writes come after the build): not a stale read.
            if crate::host::read_title(at as *const u8, bytes) {
                job.described = d;
            }
        }
        COPIES.with(|c| c.borrow_mut().push((copy, at, len)));
        return Some(job);
    }
    let mut copies = Vec::new();
    for i in 0..u64::from(count.min(MOST_GEOMETRIES)) {
        match geometry(at + i * 56, &mut copies) {
            Ok((g, decode, positions, transform, seen)) => {
                if let Some((source, triangles, swap, ib_bytes)) = decode {
                    job.decodes.push((job.geometries.len(), source, triangles, swap, ib_bytes));
                }
                if let Some((source, stride)) = positions {
                    // SAFETY: triangle descriptions (`geometry` makes only those).
                    let vertices = unsafe { g.Anonymous.Triangles.VertexCount };
                    job.positions.push((job.geometries.len(), source, vertices, stride));
                }
                if let Some((at, bytes)) = transform {
                    job.transforms.push((job.geometries.len(), at, bytes));
                }
                job.geometries.push(g);
                #[cfg(feature = "diagnostics")]
                job.sources.push(seen);
                #[cfg(not(feature = "diagnostics"))]
                let () = seen;
            }
            Err(r) => return refuse(r),
        }
    }
    COPIES.with(|c| c.borrow_mut().extend(copies));
    Some(job)
}

/// The host's sizes of `job` built in full (an update's scratch beside them), into
/// [`Job::info`]: the prebuild of the inputs the build will take, with the addresses the
/// build sets later (transforms, decoded indices and positions, the instances) present.
fn size_job(ready: &Ready, job: &mut Job) {
    let stand_in = ready.empty_gpu;
    let mut geometries = job.geometries.clone();
    for g in job.transforms.iter().map(|t| t.0) {
        geometries[g].Anonymous.Triangles.Transform3x4 = stand_in;
    }
    for g in job.decodes.iter().map(|d| d.0) {
        geometries[g].Anonymous.Triangles.IndexBuffer = stand_in;
    }
    for g in job.positions.iter().map(|p| p.0) {
        geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = stand_in;
    }
    let instances = if job.top && job.count > 0 { stand_in } else { 0 };
    // Recording fills in GPU addresses but preserves the presence of each
    // transform. Only presence, never the stand-in address, enters the hash.
    job.geom_sig = geom_signature(job.top, job.count, &geometries);
    let gpu_flags = ready.rt_host.gpu_build_flags(job.flags & !PERFORM_UPDATE);
    let inputs = host_inputs(job.top, gpu_flags, job.count, &geometries, instances);
    // SAFETY: inputs whose descriptions live through the call; D3D12 reads no address.
    unsafe { ready.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut job.info) };
}

thread_local! {
    /// Host copies the jobs being made read, with the title range: brought up to date on the
    /// list the jobs are recorded on.
    static COPIES: std::cell::RefCell<Vec<(Arc<crate::shadow::Shadow>, u64, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The component bytes of a vertex format the host builds from (tier 1.1), `None` for
/// others.
fn component(format: u32) -> Option<u64> {
    match format {
        6 | 16 | 24 => Some(4),
        10 | 34 | 13 | 37 | 11 | 35 => Some(2),
        28 | 31 | 49 | 51 => Some(1),
        _ => None,
    }
}

/// The bytes of one vertex of a format [`component`] takes.
fn vertex_bytes(format: u32) -> u64 {
    match format {
        6 => 12,
        16 | 10 | 13 | 11 => 8,
        34 | 37 | 35 | 24 | 28 | 31 => 4,
        _ => 2,
    }
}

/// What [`geometry`] says of the title's side of a geometry: its [`Source`] in diagnostics
/// builds, nothing in others.
#[cfg(feature = "diagnostics")]
type Seen = Source;
#[cfg(not(feature = "diagnostics"))]
type Seen = ();

/// Geometries of one bottom level the host builds and sizes at most (the rest of a longer
/// list are not built).
const MOST_GEOMETRIES: u32 = 1 << 16;

/// The 24-byte D3D12 inputs at `at` (type, flags, count, layout, pointer) as the host takes
/// them: the level, the D3D12 build flags (the title's bits above them dropped), the count, the
/// title address of the instance or geometry descriptions. A layout other than an array is
/// refused (with descriptions to read).
struct Header {
    top: bool,
    flags: u32,
    count: u32,
    descs: u64,
}

fn header(at: u64) -> Result<Header, Refusal> {
    let (Some(kind), Some(flags), Some(count), Some(layout), Some(descs)) =
        (read::<u32>(at), read::<u32>(at + 4), read::<u32>(at + 8), read::<u32>(at + 12), read::<u64>(at + 16))
    else {
        return Err(Refusal::Unreadable);
    };
    if count > 0 && layout != 0 {
        return Err(Refusal::Layout);
    }
    Ok(Header { top: kind == 0, flags: flags & 0x3F, count, descs })
}

/// A geometry description as the host builds it, from its 56 bytes alone ([`describe`]), and
/// the title's side of it that the build reads buffers by.
struct Described {
    desc: D3D12_RAYTRACING_GEOMETRY_DESC,
    /// The title's index and vertex formats, the description's transform field (an address, or
    /// at a prebuild a marker: 0 none, else one), index and vertex counts, index and vertex
    /// buffers (title addresses), stride (the low 15 bits), corner swap (stride bit 15).
    index_format: u32,
    vertex_format: u32,
    transform: u64,
    indices: u32,
    vertices: u32,
    ib: u64,
    vb: u64,
    stride: u64,
    swap: bool,
}

/// The geometry description (56 bytes: type, flags, transform, index format, vertex format,
/// index count, vertex count, index buffer, vertex buffer, stride) at `g` in host form, reading
/// no buffer: what the build takes ([`geometry`] sets its addresses) and the prebuild sizes
/// ([`prebuild`]), so that the title is told the sizes of what the host builds. The host's
/// formats: format 16 (quantised positions) decoded to R32G32B32_FLOAT with a stride of 12,
/// the packed index format 53 decoded to R16_UINT, three indices a triangle (what the title
/// tells its prebuilds: 57 and that count). D3D12's prebuild may look at whether an address is
/// null and at nothing behind it: each address the build will have (a transform where the
/// field is not 0, an index buffer where there is an index format, a vertex buffer where there
/// are vertices) is `stand_in` here, the others 0.
fn describe(g: u64, stand_in: u64) -> Result<Described, Refusal> {
    let r = |at: u64| read::<u32>(at).ok_or(Refusal::Unreadable);
    let r64 = |at: u64| read::<u64>(at).ok_or(Refusal::Unreadable);
    if r(g)? != 0 {
        return Err(Refusal::Procedural);
    }
    let flags = r(g + 4)?;
    let transform = r64(g + 8)?;
    let (index_format, vertex_format) = (r(g + 16)?, r(g + 20)?);
    let (indices, vertices) = (r(g + 24)?, r(g + 28)?);
    let (ib, vb) = (r64(g + 32)?, r64(g + 40)?);
    let stride_word = r64(g + 48)?;
    // The console's stride is the low 15 bits; bit 15 swaps corners 0 and 2 of a packed
    // index buffer's triangles.
    let stride = stride_word & 0x7FFF;
    let swap = stride_word & 0x8000 != 0;
    let comp = component(vertex_format).ok_or(Refusal::VertexFormat)?;
    if vertices > 0 && stride % comp != 0 {
        return Err(Refusal::Alignment);
    }
    // What the build reads: the decoded positions of format 16, else the title's vertices.
    let (vertex_host, stride_host) =
        if vertex_format == 16 { (DXGI_FORMAT_R32G32B32_FLOAT, 12) } else { (DXGI_FORMAT(vertex_format as i32), stride) };
    let (index_host, count_host) = match index_format {
        0 => (DXGI_FORMAT_UNKNOWN, 0),
        57 | 42 => (DXGI_FORMAT(index_format as i32), indices),
        53 => (DXGI_FORMAT_R16_UINT, indices / 3 * 3),
        _ => return Err(Refusal::IndexFormat),
    };
    let present = |yes: bool| if yes { stand_in } else { 0 };
    let desc = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32 & 3),
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: present(transform != 0),
                IndexFormat: index_host,
                VertexFormat: vertex_host,
                IndexCount: count_host,
                VertexCount: vertices,
                IndexBuffer: present(index_format != 0),
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: present(vertices > 0),
                    StrideInBytes: stride_host,
                },
            },
        },
    };
    Ok(Described { desc, index_format, vertex_format, transform, indices, vertices, ib, vb, stride, swap })
}

/// Keep the traversal preference consistent between sizing, builds and updates.
/// Default promotes TLAS (`top`) only: forcing `PREFER_FAST_TRACE` on static BLASes
/// inflates their size by ~1.47x on NVIDIA, causing BLAS copies into the title's fixed
/// pool slots to be refused and leaving holes in RT shadows (issue #66). Set
/// `LARP_RT_FAST_TRACE=all` to opt back into BLAS promotion or `0`/`off` to disable.
fn fast_trace_flags(top: bool, flags: u32) -> u32 {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        Off,
        TlasOnly,
        All,
    }
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("LARP_RT_FAST_TRACE").ok().as_deref().map(str::trim) {
        Some("0" | "off") => Mode::Off,
        Some("all" | "blas") => Mode::All,
        _ => Mode::TlasOnly,
    });
    let promote = match mode {
        Mode::Off => false,
        Mode::TlasOnly => top,
        Mode::All => top || flags & ALLOW_UPDATE == 0,
    };
    if promote {
        let fast_build = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0 as u32;
        let fast_trace = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32;
        (flags & !fast_build) | fast_trace
    } else {
        flags
    }
}

/// Adapted from iceboerg00/larp-amd 5414ec2 via VGLALALA/vodka-rdna 6b35050
/// and VGLALALA's VODKA #1160.
/// DXR forbids adding compaction to a source built without it. Dropping
/// it on Radeon can lose compacted copies, so rebuild on either mismatch
/// with the flags already sized in `size_job`.
fn resolved_build_flags(
    flags: u32,
    existing: Option<(bool, bool, u32, u64)>,
    top: bool,
    geom_sig: u64,
    amd: bool,
) -> u32 {
    if flags & PERFORM_UPDATE == 0 {
        return flags;
    }
    if !existing.is_some_and(|s| {
        update_compatible(s, top, flags, geom_sig) && (!amd || (s.2 ^ flags) & ALLOW_COMPACTION == 0)
    }) {
        return flags & !PERFORM_UPDATE;
    }
    // Preserve the old policy elsewhere. NVIDIA can hang (Xid 109 /
    // CardWait) on the flag or its compacted-size query during an update.
    if amd { flags } else { flags & !ALLOW_COMPACTION }
}

/// An update inherits eligibility for a later COMPACT copy (#66), even if
/// the driver workaround stripped the flag. A compacted copy also retains
/// its original build flags, but must never be compacted a second time.
fn compactable_after_build(flags: u32, updating: bool, prev_compactable: bool) -> bool {
    if updating { prev_compactable } else { flags & ALLOW_COMPACTION != 0 }
}

// Tequila v0.2.0 (vaststudios, VODKA #669). Only allocate for an actual size query.
// Remember allocation failure as well, so one batch attempts it at most once.
fn compaction_buffer<T>(
    post: &std::cell::OnceCell<Option<T>>,
    flags: u32,
    allocate: impl FnOnce() -> Option<T>,
) -> Option<&T> {
    if flags & ALLOW_COMPACTION == 0 {
        return None;
    }
    post.get_or_init(allocate).as_ref()
}

#[cfg(test)]
mod compaction_tests {
    use super::{
        ALLOW_COMPACTION, PERFORM_UPDATE, build_write_size, compactable_after_build, compaction_buffer, host_inputs,
        needs_blas_slab, resolved_build_flags,
    };

    #[test]
    fn only_updatable_structures_on_nvidia_wine_refuse_a_stable_compaction() {
        use super::{RtHost, SizeSlot, Versions, copy_plan};
        let mut versions = Versions::<u64>::new();
        let source = versions.record(256);
        versions.submit(&source, false).unwrap();
        for (wine, nvidia, updatable, whole) in [
            (true, true, true, true),
            (true, true, false, false),
            (false, true, true, false),
            (true, false, true, false),
            (false, false, true, false),
        ] {
            let host = RtHost { wine, nvidia };
            let keep_whole = host.keep_whole(updatable);
            let mut reported = 0;
            let slot = SizeSlot::new(3, keep_whole, || reported = 4096);
            assert_eq!(slot.index, 3);
            assert_eq!(slot.query, !whole);
            assert_eq!(reported, if whole { 4096 } else { 0 });
            let plan = copy_plan(&versions, None, 4096, true, keep_whole, |n| {
                assert!(!whole, "a full-size clone must not sample a compacted size");
                Some(*n)
            });
            assert_eq!(plan.compact, if whole { None } else { Some(256) });
            assert_eq!(plan.size, if whole { 4096 } else { 256 });
        }
    }

    #[test]
    fn only_nvidia_wine_orders_position_copies_before_builds() {
        for (wine, nvidia) in [(true, true), (true, false), (false, true), (false, false)] {
            let host = super::RtHost { wine, nvidia };
            assert!(!host.order_position_copies(false));
            assert_eq!(host.order_position_copies(true), wine && nvidia);
        }
    }

    #[test]
    fn nvidia_wine_updatable_gpu_build_flags_match_between_initial_build_and_refit() {
        use super::{ALLOW_UPDATE, RtHost};
        let requested = ALLOW_UPDATE | ALLOW_COMPACTION;
        for (wine, nvidia) in [(true, true), (true, false), (false, true), (false, false)] {
            let host = RtHost { wine, nvidia };
            let init_gpu = host.gpu_build_flags(requested);
            let amd = !nvidia;
            let source = (false, true, init_gpu, 123);
            let refit_resolved = resolved_build_flags(requested | PERFORM_UPDATE, Some(source), false, 123, amd);
            let refit_gpu = host.gpu_build_flags(refit_resolved);
            if wine && nvidia {
                // VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03667:
                // initial build and refit must match on ALLOW_COMPACTION.
                assert_eq!(init_gpu & ALLOW_COMPACTION, 0);
                assert_eq!(refit_gpu & ALLOW_COMPACTION, 0);
                assert_eq!(init_gpu, refit_gpu & !PERFORM_UPDATE);
                // Static (non-updatable) BLASes still allow compaction.
                assert_eq!(host.gpu_build_flags(ALLOW_COMPACTION) & ALLOW_COMPACTION, ALLOW_COMPACTION);
            } else {
                assert_eq!(init_gpu, requested);
            }
        }
    }

    #[test]
    fn compaction_requires_the_current_query_even_when_an_older_size_fits() {
        let size = |refit, update: Option<u64>| {
            super::checked_compacted_size(1024, refit, Some(&256), update.as_ref(), |n| *n)
        };
        assert_eq!(size(false, None), Some(256));
        assert_eq!(size(true, None), None); // No query on a stripped refit.
        assert_eq!(size(true, Some(0)), None); // Not yet written.
        assert_eq!(size(true, Some(1025)), None);
        assert_eq!(size(true, Some(768)), Some(768));
        assert_eq!(size(true, Some(1024)), Some(1024));
    }

    #[test]
    fn copies_require_disjoint_resolved_gpu_ranges_in_both_directions() {
        use super::disjoint_copy;
        // Different title names may resolve to the same slab address.
        assert!(!disjoint_copy(0x1000, 0x400, 0x1000, 0x100));
        assert!(!disjoint_copy(0x1000, 0x400, 0x1300, 0x200));
        assert!(!disjoint_copy(0x1000, 0x400, 0x0f00, 0x200));
        assert!(disjoint_copy(0x1000, 0x400, 0x1400, 0x200));
        assert!(disjoint_copy(0x1000, 0x400, 0x0f00, 0x100));
        assert!(!disjoint_copy(u64::MAX - 1, 2, 1, 1));
        assert!(!disjoint_copy(1, 1, u64::MAX - 1, 2));
        assert!(!disjoint_copy(1, 0, 2, 1));
    }

    #[test]
    fn promoted_refit_needs_full_storage_even_without_a_sparse_span() {
        let (compact, full) = (39_168, 62_848);
        let flags = 0x05 | ALLOW_COMPACTION;
        for top in [false, true] {
            let resolve = |source, amd| resolved_build_flags(flags | PERFORM_UPDATE, source, top, 123, amd);
            let matching = Some((top, true, flags, 123));
            let mismatch = Some((top, true, flags & !ALLOW_COMPACTION, 123));
            // A matching update still fits the compacted range. NVIDIA's
            // existing compaction workaround also keeps the refit in place.
            for refit in [resolve(matching, true), resolve(mismatch, false)] {
                assert_eq!(build_write_size(refit, full, Some(compact), compact), Some(compact));
                assert_eq!(build_write_size(refit, full, Some(compact + 1), compact), None);
                assert_eq!(build_write_size(refit, full, None, compact), None);
            }
            // An incompatible or lost source forces a full build. Only a
            // BLAS can move to a slab, and only before placement is fixed.
            for rebuild in [resolve(mismatch, true), resolve(None, true)] {
                let size = build_write_size(rebuild, full, Some(compact), full).unwrap();
                assert_eq!(size, full);
                assert_eq!(needs_blas_slab(top, compact, size), !top);
                assert_eq!(build_write_size(rebuild, full, Some(compact), compact), None);
                assert_eq!(build_write_size(rebuild, full, None, full - 1), None);
            }
        }
    }

    #[test]
    fn amd_refits_keep_matching_compaction_flags_for_both_levels() {
        for top in [false, true] {
            let source = (top, true, 0x05 | ALLOW_COMPACTION, 123);
            let flags = source.2 | PERFORM_UPDATE;
            let resolve = |amd| resolved_build_flags(flags, Some(source), top, 123, amd);
            assert_eq!(resolve(true), flags);
            assert_eq!(resolve(false), flags & !ALLOW_COMPACTION);
            let sized = host_inputs(top, source.2, 0, &[], 0);
            let refit = host_inputs(top, resolve(true), 0, &[], 0);
            assert_eq!(refit.Flags.0 as u32, sized.Flags.0 as u32 | PERFORM_UPDATE);
            // Only the AMD update queries a fresh size. A promoted build
            // can share its allocation in the same batch.
            let post = std::cell::OnceCell::new();
            assert_eq!(compaction_buffer(&post, resolve(false), || panic!()), None);
            assert!(post.get().is_none());
            assert_eq!(compaction_buffer(&post, resolve(true), || Some(42)), Some(&42));
            assert_eq!(compaction_buffer(&post, source.2, || panic!()), Some(&42));
        }
    }

    #[test]
    fn amd_rebuilds_with_the_sized_flags_when_refits_are_incompatible() {
        for top in [false, true] {
            for flags in [0x05, 0x05 | ALLOW_COMPACTION] {
                let request = flags | PERFORM_UPDATE;
                let source = (top, true, flags, 123);
                assert_eq!(resolved_build_flags(request, Some(source), top, 123, true), request);
                for incompatible in [
                    None,
                    Some((top, true, flags ^ ALLOW_COMPACTION, 123)),
                    Some((top, false, flags, 123)),
                    Some((!top, true, flags, 123)),
                    Some((top, true, flags, 124)),
                ] {
                    assert_eq!(resolved_build_flags(request, incompatible, top, 123, true), flags);
                }
                assert_eq!(resolved_build_flags(flags, None, top, 123, true), flags);
            }
        }
    }

    #[test]
    fn unflagged_refits_skip_compaction_storage_and_full_builds_share_it() {
        let post = std::cell::OnceCell::new();
        let flags = ALLOW_COMPACTION | 0x20;
        assert_eq!(compaction_buffer(&post, flags & !ALLOW_COMPACTION, || panic!()), None);
        assert!(post.get().is_none());
        // Incompatible refit promoted to a full build.
        assert_eq!(compaction_buffer(&post, flags & !0x20, || Some(42)), Some(&42));
        assert_eq!(compaction_buffer(&post, 0, || panic!()), None);
        assert_eq!(compaction_buffer(&post, ALLOW_COMPACTION, || panic!()), Some(&42));
    }

    #[test]
    fn compaction_allocation_failure_is_not_retried_per_job() {
        let post = std::cell::OnceCell::<Option<u32>>::new();
        assert_eq!(compaction_buffer(&post, ALLOW_COMPACTION, || None), None);
        assert_eq!(compaction_buffer(&post, ALLOW_COMPACTION, || panic!()), None);
    }

    #[test]
    fn in_place_update_preserves_prior_compactability() {
        // A full build with ALLOW_COMPACTION is compactable.
        assert!(compactable_after_build(ALLOW_COMPACTION, false, false));
        // On NVIDIA an in-place update's D3D12 flags have ALLOW_COMPACTION stripped, but the structure
        // stays as compactable as the full build it stands on (#66: C_COMPACT_UNFLAGGED).
        assert!(compactable_after_build(0, true, true));
        // An update of a structure that was never compactable stays not compactable.
        assert!(!compactable_after_build(0, true, false));
        // On AMD even an already compacted copy retains the original flag.
        assert!(!compactable_after_build(ALLOW_COMPACTION, true, false));
        assert!(compactable_after_build(ALLOW_COMPACTION, true, true));
        // A fresh full build without the flag is not compactable, whatever stood there before.
        assert!(!compactable_after_build(0, false, true));
    }
}

/// D3D12 inputs of a structure: `count` instances at `instances` for a top level, `geometries`
/// for a bottom level. The prebuild and the build make theirs here.
fn host_inputs(
    top: bool,
    flags: u32,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    instances: u64,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: if top {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL
        },
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(fast_trace_flags(top, flags) as i32),
        NumDescs: if top { count } else { geometries.len() as u32 },
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: if top {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances }
        } else {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometries.as_ptr() }
        },
    }
}

/// In place of the DLL's `GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream,
/// info)`: the sizes (result, scratch, update scratch) the title is told for a structure of the
/// 24-byte D3D12 inputs at `inputs` (descriptions as the build's, [`header`] and [`describe`]),
/// the host device's prebuild of them; 0 for inputs the layer does not build by their
/// description (counted by why), which the title takes as no structure. `None` without host
/// ray tracing ([`ready`]): the console library answers ([`crate::bvh`]). The stream
/// description (the console's, of a dehydrated structure) is null at every call the title
/// makes; one that is not is said once, counted and not read.
pub(crate) fn prebuild(inputs: u64, stream: u64) -> Option<[u64; 3]> {
    if off() {
        // Make the empty TLAS before the title creates views. The guest still
        // needs a nonzero size for its result and both scratch allocations.
        ready();
        return Some(if inputs == 0 { [0; 3] } else { [OFF_SIZE; 3] });
    }
    let Some(ready) = ready() else {
        C[C_PREBUILD_CONSOLE].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    if stream != 0 {
        C[C_PREBUILD_STREAM].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                stream = format_args!("{stream:#x}"),
                "host ray tracing: a prebuild with a stream description; answered with the host's sizes of its \
                 inputs, the description not read"
            );
        });
    }
    let stand_in = ready.empty_gpu;
    let sized = header(inputs).and_then(|h| {
        let mut geometries = Vec::new();
        if !h.top {
            for i in 0..u64::from(h.count.min(MOST_GEOMETRIES)) {
                geometries.push(describe(h.descs + i * 56, stand_in)?.desc);
            }
        }
        let instances = if h.top && h.count > 0 { stand_in } else { 0 };
        let gpu_flags = ready.rt_host.gpu_build_flags(h.flags);
        let inputs = host_inputs(h.top, gpu_flags, h.count, &geometries, instances);
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: inputs whose descriptions live through the call; D3D12 reads no address.
        unsafe { ready.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        Ok((h.top, h.top.then_some(h.count), info))
    });
    match sized {
        Ok((top, top_count, info)) => {
            C[if top { C_PREBUILD_TOP } else { C_PREBUILD_BOTTOM }].fetch_add(1, Ordering::Relaxed);
            if let Some(count) = top_count.filter(|_| info.ResultDataMaxSizeInBytes > 0) {
                let mut asked = top_asks();
                let most = asked.entry(info.ResultDataMaxSizeInBytes).or_insert(0);
                *most = (*most).max(count);
            }
            // A scratch of 0 is the title's word for no structure as much as a result of 0;
            // D3D12 may need none for a structure it builds: the title is told 256 bytes (the
            // scratch's alignment) for it.
            let result = info.ResultDataMaxSizeInBytes;
            let scratch = if result > 0 { info.ScratchDataSizeInBytes.max(256) } else { info.ScratchDataSizeInBytes };
            Some([result, scratch, info.UpdateScratchDataSizeInBytes])
        }
        Err(r) => {
            r.zero();
            Some([0; 3])
        }
    }
}

/// A geometry description (56 bytes) at `g` in host form ([`describe`], with the build's
/// addresses), the packed index buffer to decode for it: (host address and bias, triangles,
/// corner swap), the quantised positions to decode for it: (host address and bias of the
/// header, stride), its transform (title address, the 48 bytes there now; the description's
/// `Transform3x4` is set by [`place_transforms`]), and its title side.
#[allow(clippy::type_complexity)]
fn geometry(
    g: u64,
    copies: &mut Vec<(Arc<crate::shadow::Shadow>, u64, u64)>,
) -> Result<
    (
        D3D12_RAYTRACING_GEOMETRY_DESC,
        Option<((u64, u64), u32, bool, u32)>,
        Option<((u64, u64), u32)>,
        Option<(u64, [u32; 12])>,
        Seen,
    ),
    Refusal,
> {
    let Described { mut desc, index_format, vertex_format, transform, indices, vertices, ib, vb, stride, swap } =
        describe(g, 0)?;
    let comp = component(vertex_format).ok_or(Refusal::VertexFormat)?;
    let mut copy_of = |at: u64, len: u64| -> Result<u64, Refusal> {
        let c = crate::shadow::find(at, len).ok_or(Refusal::NoCopy)?;
        if c.left(at) < len {
            return Err(Refusal::NoCopy);
        }
        let gpu = c.gpu(at);
        copies.push((c, at, len));
        Ok(gpu)
    };
    // The title's bytes now: it wrote them before the call and does not again while the
    // record is in use ([`Job::transforms`]).
    let transform_bytes = if transform != 0 {
        Some((transform, read::<[u32; 12]>(transform).ok_or(Refusal::Unreadable)?))
    } else {
        None
    };
    // Vertex format 16, the console's quantised position ([`POSITIONS`]): its header, before
    // the vertex buffer, is read with the vertices from the same host copy.
    let quantised = vertex_format == 16;
    let mut positions = None;
    let vertex_gpu = if vertices > 0 {
        let len = u64::from(vertices - 1) * stride + vertex_bytes(vertex_format);
        let gpu = if quantised {
            let header = vb.checked_sub(HEADER).ok_or(Refusal::Header)?;
            // Readable title memory: a page that is not reads as zeros in a
            // copy. A piece's address is not memory: its system copy is
            // read (`crate::pieces`), and a header outside the vertex
            // buffer's piece is counted.
            crate::pieces::header(header, vb);
            read::<[u32; 8]>(crate::pieces::readable(header, HEADER, crate::pieces::Reader::Header)).ok_or(Refusal::Header)?;
            copy_of(header, HEADER + len)? + HEADER
        } else {
            copy_of(vb, len)?
        };
        if gpu % comp != 0 {
            return Err(Refusal::Alignment);
        }
        if quantised {
            let header = gpu - HEADER;
            // (the decoded buffer's address is set when it is made)
            positions = Some(((header & !15, header & 15), stride as u32));
            0
        } else {
            gpu
        }
    } else {
        0
    };
    let (index_gpu, decode) = match index_format {
        0 => (0, None),
        57 | 42 => {
            let size = if index_format == 57 { 2 } else { 4 };
            let gpu = copy_of(ib, u64::from(indices) * size)?;
            if gpu % size != 0 {
                return Err(Refusal::Alignment);
            }
            (gpu, None)
        }
        // 53 ([`describe`] takes no other)
        _ => {
            let len = crate::bvh::packed_indices(ib);
            if len == 0 {
                return Err(Refusal::Unreadable);
            }
            let ib_bytes = u32::try_from(len)
                .ok()
                .filter(|&n| n <= u32::MAX - 16)
                .ok_or(Refusal::Unreadable)?;
            let gpu = copy_of(ib, len)?;
            if gpu % 4 != 0 {
                return Err(Refusal::Alignment);
            }
            // (the decoded buffer's address is set when it is made)
            (0, Some(((gpu & !15, gpu & 15), indices / 3, swap, ib_bytes)))
        }
    };
    // SAFETY: triangle descriptions (`describe` makes only those).
    unsafe {
        let t = &mut desc.Anonymous.Triangles;
        t.Transform3x4 = 0;
        t.IndexBuffer = index_gpu;
        t.VertexBuffer.StartAddress = vertex_gpu;
    }
    #[cfg(feature = "diagnostics")]
    let seen = Source {
        vertices_at: vb,
        indices_at: ib,
        transform_at: transform,
        stride,
        vertex_format,
        index_format,
        swap,
        vertices,
        indices,
    };
    #[cfg(not(feature = "diagnostics"))]
    let seen = ();
    Ok((desc, decode, positions, transform_bytes, seen))
}

/// Puts the jobs' transforms ([`Job::transforms`]) in `l`'s upload memory, 48 bytes each (on
/// 16 bytes, as D3D12 asks), and points their geometries' `Transform3x4` there. Without
/// upload memory the jobs that have transforms are taken out (counted: no buffer) and their
/// structures lose any host structure. In diagnostics builds the title's bytes are read again when the list is submitted, where the mirror read
/// them before, and compared ([`transforms_checked`]).
fn place_transforms(l: &HostList, jobs: &mut Vec<Job>) {
    let n: usize = jobs.iter().map(|j| j.transforms.len()).sum();
    if n == 0 {
        return;
    }
    let Some((gpu, data)) = l.scratch(48 * n as u64) else {
        C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
        jobs.retain(|j| {
            if j.transforms.is_empty() {
                return true;
            }
            discard(j.dest);
            false
        });
        return;
    };
    let mut at = 0u64;
    for job in jobs.iter_mut() {
        for &(g, _, bytes) in &job.transforms {
            // SAFETY: `data` maps `48 * n` bytes of upload memory the list holds until it is
            // reset; `at` stays below that.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<u8>(), data.add(at as usize), 48) };
            job.geometries[g].Anonymous.Triangles.Transform3x4 = gpu + at;
            at += 48;
        }
    }
    C[C_TRANSFORMS].fetch_add(n as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    {
        let kept: Vec<(u64, [u32; 12])> =
            jobs.iter().flat_map(|j| j.transforms.iter().map(|&(_, at, bytes)| (at, bytes))).collect();
        l.defer_host(move || transforms_checked(&kept));
    }
}

/// The transforms' check (diagnostics builds), at the
/// submission of the list a call's builds were recorded on: the title's 48 bytes at each
/// transform's address against those read at the call ([`TRANSFORM_CHECK`]).
#[cfg(feature = "diagnostics")]
fn transforms_checked(kept: &[(u64, [u32; 12])]) {
    for &(at, bytes) in kept {
        let mut now = [0u32; 12];
        // SAFETY: plain data of 48 bytes.
        let to = unsafe { std::slice::from_raw_parts_mut(now.as_mut_ptr().cast::<u8>(), 48) };
        let i = if !crate::host::read_title(at as *const u8, to) {
            T_UNREADABLE
        } else if now != bytes {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    "host ray tracing: a geometry transform changed in title memory between the title's build call and \
                     the submission of its list, the build used the bytes at the call (the first 8 are said)"
                );
            }
            T_CHANGED
        } else {
            T_SAME
        };
        TRANSFORM_CHECK[i].fetch_add(1, Ordering::Relaxed);
    }
}

/// The transforms' check since the last report: the same at the submission, changed, not
/// readable.
#[cfg(feature = "diagnostics")]
static TRANSFORM_CHECK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[cfg(feature = "diagnostics")]
const T_SAME: usize = 0;
#[cfg(feature = "diagnostics")]
const T_CHANGED: usize = 1;
#[cfg(feature = "diagnostics")]
const T_UNREADABLE: usize = 2;

/// Records `jobs` on the host list of the title's list `list`: the decodes and instance
/// passes, then the builds and the compacted sizes.
fn record(list: usize, jobs: Vec<Job>, rehydrate: bool) {
    let copies = COPIES.with(|c| std::mem::take(&mut *c.borrow_mut()));
    if jobs.is_empty() {
        return;
    }
    let Some(ready) = made() else { return };
    let done = crate::list::with_recording(list as crate::object::This, |l, state| {
        for (copy, at, len) in &copies {
            copy.refresh(l, *at, *len, Ask::sized(Who::RtRange, *len));
        }
        let passes = record_jobs(ready, l, jobs, rehydrate);
        if passes {
            // Our passes set the compute root signature and pipeline.
            state.host_compute_lost();
        }
    });
    if done.is_none() {
        C[C_NO_LIST].fetch_add(1, Ordering::Relaxed);
    }
}

/// Takes the next entry for a job index from an index-sorted table list.
#[inline]
fn next_indexed<'a, T>(items: &'a [(usize, T)], cursor: &mut usize, index: usize) -> Option<&'a T> {
    while items.get(*cursor).is_some_and(|(at, _)| *at < index) {
        *cursor += 1;
    }
    let (at, item) = items.get(*cursor)?;
    if *at != index {
        return None;
    }
    *cursor += 1;
    Some(item)
}

#[cfg(test)]
mod indexed_table_tests {
    use super::next_indexed;

    #[test]
    fn sorted_cursor_matches_linear_lookup_for_sparse_indices() {
        let tables = [(1usize, 10usize), (4, 40), (7, 70)];
        let mut cursor = 0;

        for index in 0..9 {
            let expected = tables
                .iter()
                .find(|(at, _)| *at == index)
                .map(|(_, value)| value);
            assert_eq!(next_indexed(&tables, &mut cursor, index), expected);
        }
        assert_eq!(cursor, tables.len());
    }

    #[test]
    #[ignore = "microbenchmark; run in release mode with --ignored --nocapture"]
    fn benchmark_sorted_table_cursor() {
        use std::{hint::black_box, time::Instant};

        for (jobs, rounds) in [(64usize, 1_000usize), (256, 250), (1_024, 50), (4_096, 5)] {
            // Half the jobs have a table, matching a sparse set of top-level builds.
            let tables: Vec<(usize, usize)> =
                (0..jobs).step_by(2).map(|index| (index, index)).collect();

            let begin = Instant::now();
            for _ in 0..rounds {
                for job in 0..jobs {
                    black_box(
                        tables
                            .iter()
                            .find(|(at, _)| *at == job)
                            .map(|(_, value)| value),
                    );
                }
            }
            let linear = begin.elapsed();

            let begin = Instant::now();
            for _ in 0..rounds {
                let mut cursor = 0;
                for job in 0..jobs {
                    black_box(next_indexed(&tables, &mut cursor, job));
                }
            }
            let sorted = begin.elapsed();

            println!(
                "rt_table_lookup jobs={jobs} tables={} rounds={rounds} linear_find={:.2} ms sorted_cursor={:.2} ms speedup={:.2}x",
                tables.len(),
                linear.as_secs_f64() * 1_000.0,
                sorted.as_secs_f64() * 1_000.0,
                linear.as_secs_f64() / sorted.as_secs_f64().max(1e-9),
            );
        }
    }
}

/// The last output of one decoder in one recording call. All source refreshes
/// precede this pass and only its private output buffer is written. Equal SRV
/// addresses and *all* root constants therefore produce identical bytes. The
/// result is read-only after the UAV transition, through the list's own hold.
/// Never carry this across calls: even an in-place refit can change the bytes
/// behind the same address, and other lists may run in a different order.
#[derive(Default)]
struct LastDecode<const N: usize>(Option<(u64, [u32; N], u64)>);

impl<const N: usize> LastDecode<N> {
    fn output(&mut self, source: u64, constants: [u32; N], next: u64, dispatch: impl FnOnce()) -> u64 {
        if let Some((old, params, output)) = self.0
            && old == source
            && params == constants
        {
            #[cfg(feature = "diagnostics")]
            DECODES_REUSED.fetch_add(1, Ordering::Relaxed);
            return output;
        }
        dispatch();
        self.0 = Some((source, constants, next));
        next
    }
}

/// A build of [`record_jobs`] whose allocations are made, waiting to be published into
/// [`MAP`] with the others of its batch ([`publish_builds`]).
struct AcceptedBuild<'p> {
    k: usize,
    dest: u64,
    /// The build of the generation it was sized against (`None`: none stood).
    previous: Option<u64>,
    /// The title's scratch; `None`: a range of the layer's, placed at publication.
    title_scratch: Option<u64>,
    need: u64,
    post: Option<&'p Arc<PostBuild>>,
    keep_whole: bool,
    updating: bool,
    counter: usize,
    desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    /// Its record; `compactable`, `compacted` and `updated` are set at publication from
    /// the standing record then.
    structure: Structure,
}

/// Where [`publish_builds`] puts what [`record_jobs`] goes on with.
struct PublishedInto<'a> {
    list: u64,
    writes: &'a mut Vec<(usize, Arc<Range>)>,
    scratch_len: &'a mut u64,
    build_memory: &'a mut Vec<(Result<u64, u64>, u64, u64)>,
    build_resources: &'a mut Vec<ID3D12Resource>,
    slots: &'a mut u32,
    recording: &'a mut Recordings,
    descs: &'a mut Vec<(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<SizeSlot>)>,
    #[cfg(feature = "diagnostics")]
    published: &'a mut Vec<(usize, bool)>,
}

/// The destinations of one batch: a repeat must see the builds before it
/// published ([`record_jobs`] publishes the batch so far first).
#[derive(Default)]
struct DestBatch {
    seen: crate::host::FastSet<u64>,
}

impl DestBatch {
    /// True if `dest` was in the batch before.
    fn repeat(&mut self, dest: u64) -> bool {
        !self.seen.insert(dest)
    }
}

/// Whether the record at `dest` is still the generation of build `previous`
/// (`None`: none). Never erase a newer writer.
fn still_previous<T>(m: &BTreeMap<u64, Versions<T>>, dest: u64, previous: Option<u64>) -> bool {
    m.get(&dest).map(|s| s.build) == previous
}

/// Publishes `accepted` (emptied) into [`MAP`] under one write lock, in job order: each is
/// revalidated against the generation it was sized against, and a build another writer
/// overtook is dropped (after the lock is let go of: its lease and range go back) and its
/// claim of the destination given back to `access` ([`ListAccess::release`]), so a later
/// cross-list copy from the overtaking writer is not refused for a write that never happens.
fn publish_builds(accepted: &mut Vec<AcceptedBuild<'_>>, into: &mut PublishedInto<'_>, access: &mut ListAccess) {
    if accepted.is_empty() {
        return;
    }
    let mut rejected: smallvec::SmallVec<[AcceptedBuild<'_>; 2]> = smallvec::SmallVec::new();
    {
        let mut guard = map();
        let m = guard.get_or_insert_with(BTreeMap::new);
        for mut b in accepted.drain(..) {
            let visible = m.get(&b.dest).and_then(|s| s.for_list(into.list));
            if visible.map(|g| g.build) != b.previous
                || (b.updating && m.get(&b.dest).is_some_and(|s| s.has_foreign_pending(into.list)))
            {
                rejected.push(b);
                continue;
            }
            if !b.structure.top
                && let Some(r) = &b.structure.range
            {
                into.writes.push((b.k, r.clone()));
            }
            let scratch = match b.title_scratch {
                Some(at) => Ok(at),
                None => {
                    let at = *into.scratch_len;
                    *into.scratch_len += b.need.max(1).next_multiple_of(256);
                    Err(at)
                }
            };
            into.build_memory.push((scratch, b.need, b.structure.size));
            collect_build_resource(into.build_resources, &b.structure.resource);
            // Its compacted size's qword.
            let slot = b.post.map(|p| {
                *into.slots += 1;
                (p.clone(), *into.slots - 1)
            });
            let size = b.structure.size;
            let at = slot.as_ref().map(|(p, index)| {
                SizeSlot::new(*index, b.keep_whole, || {
                    // SAFETY: a unique qword in the mapped buffer, before publication
                    // under the map lock. SizeSlot excludes it from GPU queries.
                    unsafe { std::ptr::write_volatile(p.data.cast::<u64>().add(*index as usize), size) };
                })
            });
            // (an update keeps the full build's qword of the structure it updates, and its own
            // is its newest update's, [`Structure::compacted_size`])
            let prev = m.get(&b.dest).and_then(|s| s.for_list(into.list));
            if b.updating && prev.is_some_and(|s| s.resized()) {
                C[C_UPDATE_RESIZED].fetch_add(1, Ordering::Relaxed);
            }
            let (compacted, updated, prev_compactable) = if b.updating {
                (prev.and_then(|s| s.compacted.clone()), slot, prev.is_some_and(|s| s.compactable))
            } else {
                (slot, None, false)
            };
            b.structure.compactable = compactable_after_build(b.structure.build_flags, b.updating, prev_compactable);
            b.structure.compacted = compacted;
            b.structure.updated = updated;
            into.recording.put(m, b.dest, into.list, b.structure);
            into.descs.push((b.desc, b.k, at));
            C[b.counter].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            into.published.push((b.k, b.updating));
        }
    }
    // MAP is let go of: the rejected builds' resources go back, then one
    // claim each (a repeat of the destination accepted keeps its own).
    for b in rejected {
        let dest = b.dest;
        drop(b);
        access.release(dest);
    }
}

/// [`record`] on the host list `l`; whether a pass of ours ran.
fn record_jobs(ready: &Ready, l: &HostList, mut jobs: Vec<Job>, rehydrate: bool) -> bool {
    let _zone = larp_tracy::zone!("ray tracing: host structure builds recorded");
    let Ok(l4) = l.list.cast::<ID3D12GraphicsCommandList4>() else { return false };
    place_transforms(l, &mut jobs);
    if jobs.is_empty() {
        return false;
    }
    // Claim the writes before preparing instance arrays. An outstanding
    // cross-list copy must still see its exact source on every execution.
    let mut access = ListAccess::new(l.id());
    {
        let mut active = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        jobs.retain(|j| access.write(&mut active, j.dest));
    }
    if jobs.is_empty() {
        return false;
    }
    // Decoded indices ([`decoded_indices`]) and positions (12 bytes a vertex): one buffer for
    // the call.
    let decoded: u64 = jobs
        .iter()
        .flat_map(|j| {
            let indices = j.decodes.iter().map(|d| decoded_indices(d.2));
            indices.chain(j.positions.iter().map(|p| (u64::from(p.2) * 12).next_multiple_of(256)))
        })
        .sum();
    let mut passes = false;
    let mut written: Vec<ID3D12Resource> = Vec::new();
    if decoded > 0
        && let Some(out) = buffer(decoded, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "ray tracing decoded inputs")
    {
        // The decoders can read title shader writes, just like the builds.
        // Flush any coalesced title barriers and mark GPU work before dispatching.
        l.note_gpu_work();
        // SAFETY: an open list and a live buffer.
        let base = unsafe {
            // Prior title writes to vertex and index inputs are unknown.
            l.list.ResourceBarrier(&[uav_barrier()]);
            out.GetGPUVirtualAddress()
        };
        // Preserve the original allocation and offsets even on a hit. No
        // lookup table or separate sizing pass for unrelated geometries.
        let mut at = 0u64;
        let mut indices = LastDecode::default();
        if jobs.iter().any(|j| !j.decodes.is_empty()) {
            ready.decode.bind(l);
        }
        for job in &mut jobs {
            for &(g, (source, bias), triangles, swap, ib_bytes) in &job.decodes {
                // SAFETY: geometry() produces only triangle descriptions.
                let vertex_count = unsafe { job.geometries[g].Anonymous.Triangles.VertexCount };
                let constants = [triangles, u32::from(swap), bias as u32, vertex_count, ib_bytes];
                let gpu = indices.output(source, constants, base + at, || {
                    // SAFETY: an open list, live buffers (the copy is held by the list).
                    unsafe {
                        l.list.SetComputeRoot32BitConstants(0, 5, constants.as_ptr().cast(), 0);
                        l.list.SetComputeRootShaderResourceView(1, source);
                        l.list.SetComputeRootUnorderedAccessView(2, base + at);
                        l.list.Dispatch(triangles.div_ceil(2).div_ceil(64).max(1), 1, 1);
                    }
                    C[C_DECODED].fetch_add(1, Ordering::Relaxed);
                });
                job.geometries[g].Anonymous.Triangles.IndexBuffer = gpu;
                at += decoded_indices(triangles);
            }
        }
        if jobs.iter().any(|j| !j.positions.is_empty()) {
            ready.positions.bind(l);
        }
        let mut positions = LastDecode::default();
        for job in &mut jobs {
            for &(g, (source, bias), vertices, stride) in &job.positions {
                let constants = [vertices, stride, bias as u32, 0];
                let gpu = positions.output(source, constants, base + at, || {
                    // SAFETY: an open list, live buffers (the copy is held by the list).
                    unsafe {
                        l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                        l.list.SetComputeRootShaderResourceView(1, source);
                        l.list.SetComputeRootUnorderedAccessView(2, base + at);
                        l.list.Dispatch(vertices.div_ceil(64).max(1), 1, 1);
                    }
                    C[C_POSITIONS].fetch_add(1, Ordering::Relaxed);
                    C[C_POSITION_VERTICES].fetch_add(u64::from(vertices), Ordering::Relaxed);
                });
                job.geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = gpu;
                at += (u64::from(vertices) * 12).next_multiple_of(256);
            }
        }
        passes = true;
        written.push(out);
    } else if decoded > 0 {
        // No buffer: the structures with packed indices or quantised positions get none.
        jobs.retain(|j| {
            if j.decodes.is_empty() && j.positions.is_empty() {
                return true;
            }
            discard(j.dest);
            false
        });
    }
    // Snapshot only earlier BLAS commands. Defer writes to persistent instance
    // arrays until every accepted build has scratch and a destination.
    struct InstanceTable {
        out: ID3D12Resource,
        gpu: u64,
        addresses: [u64; 2],
        live: Arc<Live>,
    }
    let mut tables = Vec::new();
    let mut table_upload = None;
    for (k, job) in jobs.iter().enumerate() {
        if job.instances.is_none() {
            continue;
        }
        let Some(out) = buffer(u64::from(job.count) * 64, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "ray tracing instances")
        else {
            continue;
        };
        let live = live(l.id());
        let Some(addresses) = instance_table(&mut table_upload, &live, |live| upload_instance_table(l, live)) else {
            continue;
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { out.GetGPUVirtualAddress() };
        tables.push((k, InstanceTable { out, gpu, addresses, live }));
    }
    // The builds.
    let mut descs = Vec::new();
    // The distinct destination resources of `descs`, for scoped UAV barriers
    // around the builds (several builds may share one block resource).
    let mut build_resources: Vec<ID3D12Resource> = Vec::new();
    // Each build's scratch: the title's (a host address) or a range of the layer's buffer (an
    // offset in it, for a rehydrate).
    let mut build_memory = Vec::new();
    let mut scratch_len = 0u64;
    // The bottom levels' copies to write (job, range).
    let mut writes: Vec<(usize, Arc<Range>)> = Vec::new();
    // An incompatible refit can revert to a full build, so count the original
    // flags for capacity but allocate only after resolving the effective flags.
    let max_slots = jobs.iter().filter(|j| j.flags & ALLOW_COMPACTION != 0).count() as u64;
    let amd = larp_shader::emit::host_is_amd();
    let post = std::cell::OnceCell::new();
    let mut slots = 0u32;
    let mut recording = Recordings::default();
    // The diagnostics' notes of each published build: (job, updating).
    #[cfg(feature = "diagnostics")]
    let mut published: Vec<(usize, bool)> = Vec::new();
    {
        // Accepted builds wait here and are published under one MAP write
        // lock per batch ([`publish_builds`]), not one per job.
        let mut accepted: Vec<AcceptedBuild<'_>> = Vec::with_capacity(jobs.len());
        let mut dests = DestBatch::default();
        // Every job's visible generation (`for_list`) and foreign-pending state, under one MAP read lock.
        let snapshot: Vec<(Option<Arc<Generation>>, bool)> = {
            let guard = map_read();
            jobs.iter()
                .map(|j| {
                    guard.as_ref().and_then(|m| m.get(&j.dest)).map_or((None, false), |v| {
                        (v.for_list(l.id()).cloned(), v.has_foreign_pending(l.id()))
                    })
                })
                .collect()
        };
        let mut published_into = PublishedInto {
            list: l.id(),
            writes: &mut writes,
            scratch_len: &mut scratch_len,
            build_memory: &mut build_memory,
            build_resources: &mut build_resources,
            slots: &mut slots,
            recording: &mut recording,
            descs: &mut descs,
            #[cfg(feature = "diagnostics")]
            published: &mut published,
        };
        let mut table_cursor = 0;
        for (k, job) in jobs.iter_mut().enumerate() {
            // Re-resolve after placement. Only refit against or reuse mutable
            // slab/range memory from generations ordered before this recording
            // (`for_list`), never an unsubmitted foreign list's pending build.
            // A destination already in this batch is read again once the
            // builds before it are published.
            let (previous, foreign_pending) = if dests.repeat(job.dest) {
                publish_builds(&mut accepted, &mut published_into, &mut access);
                current_for_list(job.dest, l.id())
            } else {
                snapshot[k].clone()
            };
            let (source, was_compactable, old_lease) = if foreign_pending {
                (None, false, None)
            } else {
                previous.as_ref().map_or((None, false, None), |s| {
                    (Some(s.update_source()), s.compactable, s.lease.clone())
                })
            };
            let geom_sig = job.geom_sig;
            let flags = resolved_build_flags(job.flags, source, job.top, geom_sig, amd);
            let updating = flags & PERFORM_UPDATE != 0;
            if job.flags & PERFORM_UPDATE != 0 && !updating {
                C[C_UPDATE_WITHOUT].fetch_add(1, Ordering::Relaxed);
            }
            let need = job.scratch_size(updating);
            // The title's scratch (a host address), or `None`: a range of
            // the layer's buffer, its offset given at publication.
            let title_scratch = match job.scratch {
                Some((gpu, range)) => {
                    let Some(at) = access.recheck_scratch(job.dest, gpu, range, need) else { continue };
                    Some(at)
                }
                None => None,
            };
            let instances = next_indexed(&tables, &mut table_cursor, k);
            if job.top {
                if job.count > 0 && instances.is_none() {
                    Refusal::NoCopy.count();
                    discard_previous(job.dest, previous.as_ref());
                    continue;
                }
                // Even an empty TLAS may be bound before a later nonempty build.
                job.array = instance_array(job.dest, u64::from(job.count) * 4);
                if job.array.is_none() {
                    discard_previous(job.dest, previous.as_ref());
                    continue;
                }
            }
            let (holds, ranges) = instances.map_or((None, None), |t| {
                (Some(t.live.holds.clone()), Some(t.live.ranges.clone()))
            });
            let instance_descs = instances.map_or(0, |t| t.gpu);
            let info = job.info;
            // Keep the driver allocation outside the structure map's write lock.
            let updatable = flags & ALLOW_UPDATE != 0;
            let keep_whole = ready.rt_host.keep_whole(updatable);
            let gpu_flags = ready.rt_host.gpu_build_flags(flags);
            let inputs = host_inputs(job.top, gpu_flags, job.count, &job.geometries, instance_descs);
            // A refit or NVIDIA/Wine keep_whole build can omit ALLOW_COMPACTION
            // on the GPU. If the title asks for its size, answer on the CPU
            // without restoring the flag on the GPU or allocating a query.
            let post_flags = if keep_whole && !job.posts.is_empty() { job.flags } else { gpu_flags };
            let post_for_job = if updating && !was_compactable {
                None
            } else {
                compaction_buffer(&post, post_flags, || post_build(max_slots))
            };
            // Reuse a slab lease for a matching level if the build fits.
            // Refits stay in place and use the standing structure's size.
            let placed = match &job.placement {
                Placement::Block { resource, span, capacity } => {
                    Some((resource.clone(), job.dest, None, span.clone(), *capacity))
                }
                Placement::Slab => {
                    let reuse = old_lease.filter(|l| {
                        source.is_some_and(|s| s.0 == job.top) && (updating || l.len >= info.ResultDataMaxSizeInBytes)
                    });
                    if reuse.is_some() {
                        C[C_IN_PLACE].fetch_add(1, Ordering::Relaxed);
                    }
                    reuse.or_else(|| Lease::take(info.ResultDataMaxSizeInBytes).map(Arc::new)).map(|l| {
                        let capacity = l.len;
                        (l.resource.clone(), l.gpu, Some(l), None, capacity)
                    })
                }
            };
            let Some((resource, gpu, lease, span, capacity)) = placed else {
                discard_previous(job.dest, previous.as_ref());
                continue;
            };
            if updating && !previous.as_ref().is_some_and(|s| s.gpu == gpu) {
                discard_previous(job.dest, previous.as_ref());
                continue;
            }
            let standing = previous.as_ref().map(|s| s.size);
            let Some(size) = build_write_size(flags, info.ResultDataMaxSizeInBytes, standing, capacity) else {
                C[C_LARGER].fetch_add(1, Ordering::Relaxed);
                discard_previous(job.dest, previous.as_ref());
                continue;
            };
            // A bottom level's copy: in its own range again where its structure is built in
            // place (an update always is) and the range is large enough, else in a new one. A
            // top level built before keeps the range it was built with, so a structure built
            // in place whose copy moved is read through its old copy until the next top-level
            // build: positions of before, bounded by that copy's own counts.
            let range = if job.top {
                job.array.clone()
            } else {
                let (len, triangles) = copy_len(&job.geometries);
                let own = (!foreign_pending)
                    .then(|| {
                        previous.as_ref()
                            .filter(|s| !s.top && s.gpu == gpu)
                            .and_then(|s| s.range.clone())
                            .filter(|r| r.len >= len)
                    })
                    .flatten();
                if triangles == 0 {
                    None
                } else if let Some(own) = own {
                    POS[X_IN_PLACE].fetch_add(1, Ordering::Relaxed);
                    Some(own)
                } else {
                    allocate(len, triangles, false)
                }
            };
            let counter = match (rehydrate, job.top, updating) {
                (true, ..) => C_REHYDRATES,
                (_, true, _) => C_TOPS,
                (_, _, true) => C_UPDATES,
                _ => C_BUILDS,
            };
            accepted.push(AcceptedBuild {
                k,
                dest: job.dest,
                previous: previous.as_ref().map(|s| s.build),
                title_scratch,
                need,
                post: post_for_job,
                keep_whole,
                updating,
                counter,
                desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu,
                    Inputs: inputs,
                    SourceAccelerationStructureData: if updating { gpu } else { 0 },
                    ScratchAccelerationStructureData: 0,
                },
                structure: Structure {
                    resource,
                    gpu,
                    size,
                    lease,
                    span,
                    top: job.top,
                    updatable,
                    build_flags: gpu_flags & !PERFORM_UPDATE,
                    geom_sig,
                    holds,
                    range,
                    ranges,
                    compactable: compactable_after_build(flags, updating, false),
                    compacted: None,
                    refitted: updating,
                    updated: None,
                },
            });
        }
        publish_builds(&mut accepted, &mut published_into, &mut access);
    }
    #[cfg(feature = "diagnostics")]
    for (k, updating) in published {
        let job = &mut jobs[k];
        if job.top {
            if let Some((_, t)) = tables.iter().find(|(i, _)| *i == k) {
                count_instances(&job.described, &t.live.table, &t.live.offsets);
            }
            let described = Arc::new(std::mem::take(&mut job.described));
            with(&TOPS, |m| {
                let builds = m.entry(job.dest).or_default();
                builds.push_front(described);
                builds.truncate(KEPT_BUILDS);
            });
        } else {
            let how = match (rehydrate, updating, job.flags & 0x20 != 0) {
                (true, ..) => "rehydrated",
                (_, true, _) => "updated",
                (_, false, true) => "built (an update without a structure)",
                _ => "built",
            };
            let geometries = job
                .geometries
                .iter()
                .enumerate()
                .map(|(g, d)| {
                    // SAFETY: triangle descriptions (`geometry` makes only those).
                    let t = unsafe { d.Anonymous.Triangles };
                    Geometry {
                        vertex_format: t.VertexFormat.0 as u32,
                        stride: t.VertexBuffer.StrideInBytes,
                        vertices: t.VertexCount,
                        index_format: t.IndexFormat.0 as u32,
                        indices: t.IndexCount,
                        transform: t.Transform3x4 != 0,
                        packed: job.decodes.iter().any(|x| x.0 == g),
                        quantised: job.positions.iter().any(|x| x.0 == g),
                        opaque: d.Flags.0 & 1 != 0,
                        source: job.sources[g],
                    }
                })
                .collect();
            with(&MADE, |m| m.insert(job.dest, Made { how: how.to_owned(), geometries }));
        }
    }
    let post = post.into_inner().flatten().filter(|_| slots != 0);
    // Failed batches can only have dispatched decoders into private buffers.
    let finish_preparation = || {
        for w in &written {
            l.keep(w);
        }
        if passes {
            // SAFETY: an open list with preparation dispatches to order.
            unsafe { l.list.ResourceBarrier(&[uav_barrier()]) };
        }
        passes
    };
    if descs.is_empty() {
        return finish_preparation();
    }
    // The layer's scratch, for a rehydrate call's builds.
    SCRATCH_MOST.fetch_max(scratch_len, Ordering::Relaxed);
    let scratch = if scratch_len == 0 {
        None
    } else {
        let Some(scratch) = buffer(scratch_len, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "ray tracing scratch") else {
            // Dropping the unattached recording cancels exactly these builds.
            return finish_preparation();
        };
        Some(scratch)
    };
    l.hold(Box::new(access));
    l.note_rt_write();
    let mut instances_prepared = InstanceBatch::default();
    let mut bound_table = None;
    let mut table_cursor = 0;
    for (_, k, _) in &descs {
        let Some(table) = next_indexed(&tables, &mut table_cursor, *k) else { continue };
        let job = &jobs[*k];
        let (source, bias) = job.instances.unwrap();
        let array = job.array.as_ref().unwrap();
        let addresses = table.addresses;
        let (first, synchronize) = instances_prepared.push(array.at, passes);
        if first {
            ready.copies.instances.bind(l);
            l.keep(&ready.counts);
        }
        let array_gpu = ready.copies.gpu + array.at;
        let out_gpu = table.gpu;
        // SAFETY: an open list, live buffers.
        unsafe {
            let constants = [job.count, table.live.entries, bias, 0];
            l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            l.list.SetComputeRootShaderResourceView(1, source - u64::from(bias));
            if bound_table != Some(addresses) {
                l.list.SetComputeRootShaderResourceView(2, addresses[0]);
                l.list.SetComputeRootShaderResourceView(3, addresses[1]);
                bound_table = Some(addresses);
            }
            l.list.SetComputeRootUnorderedAccessView(4, out_gpu);
            if first {
                l.list.SetComputeRootUnorderedAccessView(
                    5,
                    ready.counts_gpu + u64::from(larp_shader::emit::sites::RT_COUNTS) * 4,
                );
            }
            l.list.SetComputeRootUnorderedAccessView(6, array_gpu);
            match synchronize {
                InstanceWait::None => {}
                // The title may have produced the input descriptors by compute.
                InstanceWait::PriorWork => l.list.ResourceBarrier(&[uav_barrier()]),
                InstanceWait::SameArray => l.list.ResourceBarrier(&[pool_uav_barrier(&ready.copies._pool)]),
            }
            l.list.Dispatch(job.count.div_ceil(64), 1, 1);
        }
        POS[X_ARRAYS].fetch_add(1, Ordering::Relaxed);
        passes = true;
        written.push(table.out.clone());
    }
    if !written.is_empty() {
        let barriers: Vec<_> = written
            .iter()
            .map(|w| transition(w, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
            .collect();
        // SAFETY: an open list, live buffers in unordered access.
        unsafe { l.list.ResourceBarrier(&barriers) };
        for w in &written {
            l.keep(w);
        }
    }
    // SAFETY: a live buffer.
    let base = scratch.as_ref().map_or(0, |s| unsafe { s.GetGPUVirtualAddress() });
    // If a preparation pass started this batch, it already ordered prior
    // title work. The output transitions above order the decoded build inputs.
    let mut before = Vec::new();
    if !passes {
        // Unknown title inputs, prior traversals, scratch and position-pool reads.
        before.push(uav_barrier());
    }
    if let Some(p) = &post {
        before.push(transition(&p.resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    }
    if !before.is_empty() {
        // SAFETY: an open list; the post-build buffer starts in common.
        unsafe { l4.ResourceBarrier(&before) };
    }
    l.used_pipeline_static("[layer: host ray-tracing builds]");
    // The copies of the positions, from what the builds read.
    if !writes.is_empty() {
        write_copies(&ready.copies, l, &jobs, &writes);
        passes = true;
    }
    l.flush_pending_barriers();
    if ready.rt_host.order_position_copies(passes) {
        // NVIDIA/vkd3d-proton can hang if RTAS builds overlap preceding layer
        // compute dispatches (DECODE, POSITIONS, INSTANCES, or position copies;
        // #6204). This is separate from the inter-build scratch barriers.
        // SAFETY: an open list, after any layer compute passes and before any build.
        unsafe { l4.ResourceBarrier(&[uav_barrier()]) };
    }
    crate::cardzones::own(l, "layer: ray-tracing structure builds");
    // SAFETY: an open list; the structures, scratch and inputs live while the list holds
    // them; the geometry descriptions live through the calls.
    unsafe {
        // (the post-build buffer's GPU address: a live buffer)
        let post_gpu = post.as_ref().map_or(0, |p| p.resource.GetGPUVirtualAddress());
        // Whether any build's scratch is the title's (its resource is not
        // known here, so an inter-build barrier then stays global).
        let title_scratch = build_memory.iter().any(|(at, ..)| at.is_ok());
        let mut batch = (descs.len() > 1).then(BuildBatch::default);
        for ((desc, k, slot), (at, scratch_size, result_size)) in descs.iter_mut().zip(build_memory) {
            desc.ScratchAccelerationStructureData = match at {
                Ok(title) => title,
                Err(offset) => base + offset,
            };
            if batch.as_mut().is_some_and(|batch| {
                batch.push(
                    jobs[*k].top,
                    desc.DestAccelerationStructureData,
                    result_size,
                    desc.ScratchAccelerationStructureData,
                    scratch_size,
                )
            }) {
                l4.ResourceBarrier(&build_barriers(&build_resources, scratch.as_ref(), title_scratch));
            }
            let info = slot.filter(|s| s.query).map(|s| D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: post_gpu + 8 * u64::from(s.index),
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            });
            l4.BuildRaytracingAccelerationStructure(desc, info.as_ref().map(std::slice::from_ref));
        }
        // Also order the shared position/instance pool, counters, title scratch
        // and later title writes to inputs read here, including on rehydrate.
        let mut after = vec![uav_barrier()];
        if let Some(p) = &post {
            after.push(transition(&p.resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE));
        }
        l4.ResourceBarrier(&after);
    }
    recording.attach(l);
    give_sizes(l, post.as_ref(), &jobs, &descs);
    if let Some(scratch) = &scratch {
        l.keep(scratch);
    }
    drop(jobs);
    passes
}

/// Instance dispatches share a pipeline and can overlap when they write
/// different pool allocations. The diagnostic count uses an atomic add.
#[derive(Default)]
struct InstanceBatch {
    arrays: std::collections::HashSet<u64>,
}

#[derive(Debug, PartialEq, Eq)]
enum InstanceWait {
    None,
    PriorWork,
    SameArray,
}

impl InstanceBatch {
    /// Whether to bind the pass and whether to order preceding GPU work.
    fn push(&mut self, at: u64, already_ordered: bool) -> (bool, InstanceWait) {
        let first = self.arrays.is_empty();
        let repeated = !self.arrays.insert(at);
        let wait = if first && !already_ordered {
            InstanceWait::PriorWork
        } else if repeated {
            // This orders all preceding writes to the pool, so only
            // remember the array about to be written in the new interval.
            self.arrays.clear();
            self.arrays.insert(at);
            InstanceWait::SameArray
        } else {
            InstanceWait::None
        };
        (first, wait)
    }
}

/// Builds at one level can overlap while both results and scratch are
/// disjoint. Updates in this path read their own destination. A TLAS can
/// read any mapped BLAS, so changing levels ends the batch.
#[derive(Default)]
struct BuildBatch {
    top: Option<bool>,
    results: BTreeMap<u64, u64>,
    scratch: BTreeMap<u64, u64>,
}

impl BuildBatch {
    /// Adds a build and says whether a UAV barrier must precede it.
    fn push(&mut self, top: bool, dest: u64, result_size: u64, scratch: u64, scratch_size: u64) -> bool {
        let dest_end = dest.saturating_add(result_size.max(1));
        let scratch_end = scratch.saturating_add(scratch_size.max(1));
        let overlaps = |ranges: &BTreeMap<u64, u64>, at, end| {
            ranges.range(..end).next_back().is_some_and(|(_, &last_end)| at < last_end)
        };
        let barrier = self.top.is_some_and(|old| old != top)
            || overlaps(&self.results, dest, dest_end)
            || overlaps(&self.scratch, scratch, scratch_end)
            || overlaps(&self.results, scratch, scratch_end)
            || overlaps(&self.scratch, dest, dest_end);
        if barrier {
            self.results.clear();
            self.scratch.clear();
        }
        self.top = Some(top);
        self.results.insert(dest, dest_end);
        self.scratch.insert(scratch, scratch_end);
        barrier
    }
}

#[cfg(test)]
mod uav_barrier_tests {
    use super::{build_barriers, scoped_uav_barriers, uav_barrier, uav_barriers_or_global};
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_TYPE_UAV, ID3D12Resource};

    /// Whether `barrier` is the global UAV barrier (`pResource` null).
    fn is_global(barrier: &D3D12_RESOURCE_BARRIER) -> bool {
        // SAFETY: every barrier here was just built as a UAV barrier.
        unsafe { barrier.Anonymous.UAV.pResource.is_none() }
    }

    #[test]
    fn inter_build_barrier_falls_back_to_global_for_unknown_scratch() {
        // The fallback is exactly one global UAV barrier (`pResource` null).
        let fallback = uav_barriers_or_global(std::iter::empty::<&ID3D12Resource>());
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
        assert!(is_global(&fallback[0]));
        assert!(scoped_uav_barriers(std::iter::empty::<&ID3D12Resource>()).is_empty());
        let global = uav_barrier();
        assert_eq!(global.Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
        assert!(is_global(&global));
        // A build on the title's scratch (resource unknown) stays global too.
        let titled = build_barriers(&[], None, true);
        assert_eq!(titled.len(), 1);
        assert!(is_global(&titled[0]));
        let no_scratch = build_barriers(&[], None, false);
        assert_eq!(no_scratch.len(), 1);
        assert!(is_global(&no_scratch[0]));
    }
}

#[cfg(test)]
mod build_batch_tests {
    use super::{
        BuildBatch, InstanceBatch, InstanceWait, LastDecode, changed_position_views, instance_table, ordered_scratch_addresses,
        scratch_range,
    };
    use std::sync::Arc;

    #[test]
    fn decode_sharing_checks_the_full_view_and_every_shader_constant() {
        fn check<const N: usize>(params: [u32; N]) {
            let mut pass = LastDecode::default();
            let mut calls = 0usize;
            assert_eq!(pass.output(0x1000, params, 0x8000, || calls += 1), 0x8000);
            assert_eq!(pass.output(0x1000, params, 0x8100, || panic!("duplicate")), 0x8000);
            // Identical low address bits and constants, different GPU mapping.
            assert_eq!(pass.output(0x1_0000_1000, params, 0x8200, || calls += 1), 0x8200);
            assert_eq!(calls, 2);
            for i in 0..N {
                let mut changed = params;
                changed[i] ^= 1;
                assert_eq!(pass.output(0x1_0000_1000, changed, 0x8300, || calls += 1), 0x8300);
                assert_eq!(pass.output(0x1_0000_1000, params, 0x8400, || calls += 1), 0x8400);
            }
            assert_eq!(calls, 2 + 2 * N);
        }
        check([77, 1, 4, 512, 4096]); // triangles, swap, bias, vertex bound, stream bound
        check([512, 12, 8, 0]); // vertices, stride, bias, reserved
    }

    #[test]
    fn refits_and_independent_recordings_never_inherit_decode_addresses() {
        let params = [512, 12, 8, 0];
        let mut first = LastDecode::default();
        let mut concurrent = LastDecode::default();
        let mut calls = 0;
        assert_eq!(first.output(0x1000, params, 0x8000, || calls += 1), 0x8000);
        assert_eq!(concurrent.output(0x1000, params, 0x9000, || calls += 1), 0x9000);
        assert_eq!(first.output(0x1000, params, 0x8100, || panic!("lost first result")), 0x8000);
        // A refit refreshes the same source address in a new recording call.
        let mut refit = LastDecode::default();
        assert_eq!(refit.output(0x1000, params, 0xa000, || calls += 1), 0xa000);
        assert_eq!(calls, 3);
    }

    #[test]
    fn scratch_ranges_follow_address_order_and_ignore_duplicate_starts() {
        let inputs = [0x5000, 0x1000, 0, 0x1100, 0x1000];
        let sorted = ordered_scratch_addresses(&inputs);
        assert_eq!(scratch_range(&sorted, 0x1000, 0x1000), 0x100);
        assert_eq!(scratch_range(&sorted, 0x1100, 0x200), 0x200);
        assert_eq!(scratch_range(&sorted, 0x5000, 0x800), 0x800);
        assert_eq!(inputs[0], 0x5000);
        assert!(matches!(ordered_scratch_addresses(&sorted), std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn position_views_rebind_only_when_their_gpu_address_changes() {
        let mut previous = None;
        assert_eq!(changed_position_views(&mut previous, [0, 2, 3, 4]), [true; 4]);
        assert_eq!(changed_position_views(&mut previous, [0, 2, 3, 4]), [false; 4]);
        assert_eq!(changed_position_views(&mut previous, [0, 5, 3, 6]), [false, true, false, true]);
        assert_eq!(changed_position_views(&mut previous, [0, 5, 3, 6]), [false; 4]);
    }

    #[test]
    fn instance_dispatches_bind_once_and_wait_for_prior_work_or_a_reused_array() {
        let mut instances = InstanceBatch::default();
        assert_eq!(instances.push(0x1000, false), (true, InstanceWait::PriorWork));
        assert_eq!(instances.push(0x2000, true), (false, InstanceWait::None));
        assert_eq!(instances.push(0x1000, true), (false, InstanceWait::SameArray));
        assert_eq!(instances.push(0x2000, true), (false, InstanceWait::None));
        assert_eq!(instances.push(0x2000, true), (false, InstanceWait::SameArray));

        let mut with_decodes = InstanceBatch::default();
        assert_eq!(with_decodes.push(0x1000, true), (true, InstanceWait::None));
    }

    #[test]
    fn instance_upload_reuses_only_the_same_snapshot_and_retries_failure() {
        let first = Arc::new(1);
        let second = Arc::new(1);
        let mut cached = None;
        assert_eq!(instance_table(&mut cached, &first, |_| Some([16, 32])), Some([16, 32]));
        assert_eq!(instance_table(&mut cached, &first, |_| panic!("already uploaded")), Some([16, 32]));
        assert_eq!(instance_table(&mut cached, &second, |_| None), None);
        assert_eq!(instance_table(&mut cached, &first, |_| panic!("failed upload did not replace it")), Some([16, 32]));
        assert_eq!(instance_table(&mut cached, &second, |_| Some([48, 64])), Some([48, 64]));
    }

    #[test]
    fn interleaved_scratch_and_results_end_the_batch() {
        let mut batch = BuildBatch::default();
        assert!(!batch.push(false, 0x1000, 0x200, 0x8000, 0x200));
        assert!(batch.push(false, 0x8100, 0x200, 0x9000, 0x200));
        assert!(batch.push(false, 0x6000, 0x200, 0x8000, 0x200));
    }

    #[test]
    fn builds_share_an_end_barrier_until_result_scratch_or_level_changes() {
        let mut batch = BuildBatch::default();
        assert!(!batch.push(false, 0x1000, 0x100, 0x8000, 0x100));
        assert!(!batch.push(false, 0x1100, 0x100, 0x8100, 0x100));
        assert!(batch.push(false, 0x1200, 0x100, 0x8180, 0x100));
        assert!(!batch.push(false, 0x1000, 0x100, 0x8000, 0x100));
        assert!(batch.push(false, 0x1000, 0x100, 0x9000, 0x100));
        assert!(batch.push(true, 0x2000, 0x100, 0xA000, 0x100));
        assert!(!batch.push(true, 0x2100, 0x100, 0xA100, 0x100));
        assert!(batch.push(false, 0x3000, 0x100, 0xB000, 0x100));
    }
}

/// D3D12's (and the title's build descriptions') `ALLOW_COMPACTION` build flag.
const ALLOW_COMPACTION: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
const ALLOW_UPDATE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32;
const PERFORM_UPDATE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;

/// A [`PostBuild`] of `qwords` qwords, zeroed; `None` (counted: no buffer) when it cannot be
/// made, and then the call's structures have no compacted size.
fn post_build(qwords: u64) -> Option<Arc<PostBuild>> {
    let (resource, data) = host()?.shared_scratch(crate::hostmem::Pool::RayTracing, qwords * 8).or_else(|| {
        C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
        None
    })?;
    crate::host::name(&resource, || "host ray tracing: compacted sizes".into());
    // SAFETY: the mapping of a buffer of that many bytes.
    unsafe { std::ptr::write_bytes(data, 0, qwords as usize * 8) };
    Some(Arc::new(PostBuild { resource, data }))
}

/// After the builds of [`record_jobs`] on `l` (their post-build information
/// written into `post`, in unordered access), each title ask for a compacted size of a
/// structure built here is answered: the qword copied from `post` into the host copy of the
/// title's destination, declared written, so that the layer puts it back into title memory
/// after the submission, where the title reads it (`gbuf_readback_size_qword_then_alloc_q`,
/// two BVH frames later). As a title copy into that memory is (`list.rs` `copy_owned`): a
/// buffer object there leaves its class first; a destination whose copy is the GPU's own
/// memory, or that has no copy, is not answered (counted).
fn give_sizes(
    l: &HostList,
    post: Option<&Arc<PostBuild>>,
    jobs: &[Job],
    descs: &[(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<SizeSlot>)],
) {
    if let Some(post) = post {
        l.keep(&post.resource);
    }
    let mut copied = PostCopyBarriers::default();
    for (_, k, slot) in descs {
        let job = &jobs[*k];
        if job.posts.is_empty() {
            continue;
        }
        let (Some(post), Some(slot)) = (post, slot) else {
            // Built without ALLOW_COMPACTION, or the call's post-build buffer could not be
            // made.
            let why = if job.flags & ALLOW_COMPACTION == 0 { C_POST_UNFLAGGED } else { C_POST_NO_BUFFER };
            C[why].fetch_add(job.posts.len() as u64, Ordering::Relaxed);
            continue;
        };
        for &dest in &job.posts {
            // At a piece's address (`crate::pieces`): not memory; refused.
            if crate::pieces::holds(dest, 8) {
                crate::pieces::refused(crate::pieces::Refused::PostBuild, dest, 8);
                continue;
            }
            crate::bufobj::destination(dest as usize, 8);
            // The destination is a slot of the title's staging buffer, memory the GPU owns
            // (the write-combined heap): the size is stored there when the list has run, and
            // the slot remembers its answer for the title's own copy of it into the entry's
            // readback buffer ([`size_copied`]), which is what its CPU reads.
            if crate::regions::owned(dest as usize, 8) {
                let from = post.data as usize + 8 * slot.index as usize;
                l.defer_write(dest as *mut u8, crate::queue::Written::Mapped(from), 8);
                let old = SLOTS.lock().unwrap_or_else(|e| e.into_inner()).insert(dest, (post.clone(), from));
                drop(old);
                continue;
            }
            let Some(copy) = crate::shadow::find(dest, 8).filter(|c| c.left(dest) >= 8 && !c.owned() && !c.uploaded())
            else {
                C[C_POST_NO_COPY].fetch_add(1, Ordering::Relaxed);
                continue;
            };
            copy.refresh(l, dest, 8, Ask::sized(Who::RtRange, 8));
            copy.gpu_writes(l, dest, 8);
            l.flush_pending_barriers();
            // SAFETY: an open list; both buffers live while the list holds them (the copy is
            // kept by its refresh).
            let offset = 8 * u64::from(slot.index);
            unsafe { l.list.CopyBufferRegion(&copy.buffer, copy.offset(dest), &post.resource, offset, 8) };
            C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
            copied.push(&copy.buffer);
        }
    }
    // Order GPU post-build size copies (`COPY_DEST`) before any subsequent
    // shader reads/writes in the same list.
    if !copied.buffers.is_empty() {
        crate::barriers::wait(l, crate::barriers::Wait::CopyAfter);
    }
}

/// The distinct destination buffers of [`give_sizes`]' copies, each held,
/// in first-copied order (a few: the inline eight cover a batch).
#[derive(Default)]
struct PostCopyBarriers {
    buffers: smallvec::SmallVec<[ID3D12Resource; 8]>,
}

impl PostCopyBarriers {
    fn push(&mut self, buffer: &ID3D12Resource) {
        if self.buffers.iter().all(|b| b.as_raw() != buffer.as_raw()) {
            self.buffers.push(buffer.clone());
        }
    }

    /// A scoped UAV barrier per buffer copied into; none if none was.
    #[allow(dead_code)]
    fn barriers(&self) -> Vec<D3D12_RESOURCE_BARRIER> {
        scoped_uav_barriers(self.buffers.iter())
    }
}

/// Thread groups a pass of ours dispatches at most in x; its threads step by the threads
/// dispatched (D3D12's limit is 65535).
const MOST_GROUPS: u32 = 65535;

/// The instance counts the title asked top-level sizes for ([`prebuild`]): the host's size to
/// the largest count answered with it. The title sizes a top level's memory once, by a
/// prebuild of its capacity (`xmem_bvh_tlas_prebuild`), and builds any count up to that there.
static TOP_ASKS: Mutex<BTreeMap<u64, u32>> = Mutex::new(BTreeMap::new());

fn top_asks() -> std::sync::MutexGuard<'static, BTreeMap<u64, u32>> {
    TOP_ASKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The top levels' instance arrays by the structure's name, from its first build until the
/// title gives the memory at that name back ([`arrays_end`]). Taken with no other lock of this
/// module held but the pool's inside it.
static ARRAYS: Mutex<BTreeMap<u64, Arc<Range>>> = Mutex::new(BTreeMap::new());

fn arrays() -> std::sync::MutexGuard<'static, BTreeMap<u64, Arc<Range>>> {
    ARRAYS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title gives `len` bytes of structure memory at `at` back: the instance arrays of the
/// top levels named there go (a list or record that holds one keeps it until it is reset or
/// replaced).
fn arrays_end(at: u64, len: u64) {
    let ended: Vec<Arc<Range>> = {
        let mut a = arrays();
        let names: Vec<u64> = a.range(at..at + len.max(1)).map(|(&n, _)| n).collect();
        names.into_iter().filter_map(|n| a.remove(&n)).collect()
    };
    drop(ended);
}

/// The range of top-level `dest`'s instance array: one for the structure's name, at one place
/// from its first build on. The structure is built in place at its name, so a list recorded
/// before a build and run after it traces the new structure: the array it bound when it was
/// recorded ([`structure`]) must be the one that build writes, in the same list order. So the
/// array is made for every count the title can build there: the largest count it asked a
/// top-level size for that fits the range it gave the structure ([`TOP_ASKS`]: its capacity),
/// and no less than this build's. A build of more instances than the array holds gets a new
/// one at another place (counted: must be 0; a list recorded before then reads the old one,
/// which is short of the new structure's instances). `None` when the pool has no room
/// (counted): the top level gets no host structure.
fn instance_array(dest: u64, len: u64) -> Option<Arc<Range>> {
    if let Some(r) = arrays().get(&dest).filter(|r| r.len >= len) {
        return Some(r.clone());
    }
    // The title's arena entries take a lock of its own: with none of ours held.
    let given = range_at(dest).map_or(0, |r| r.1);
    let most = top_asks().range(..=given).map(|(_, &count)| count).max().unwrap_or(0);
    let mut a = arrays();
    if let Some(r) = a.get(&dest).filter(|r| r.len >= len) {
        return Some(r.clone());
    }
    let made = allocate((u64::from(most) * 4).max(len), 0, true)?;
    let old = a.insert(dest, made.clone());
    drop(a);
    if old.is_some() {
        POS[X_ARRAYS_MOVED].fetch_add(1, Ordering::Relaxed);
    }
    Some(made)
}

/// Records [`TRIANGLES`] for each bottom level of `writes` (its job in `jobs`, its range):
/// one dispatch a geometry, from the geometry descriptions as the build takes them (the
/// decoded indices and positions in place of the console's formats).
fn write_copies(copies: &Copies, l: &HostList, jobs: &[Job], writes: &[(usize, Arc<Range>)]) {
    l.used_pipeline_static("[layer: position copies]");
    crate::cardzones::own(l, "layer: position copies for the builds");
    copies.triangles.bind(l);
    let align = |a: u64| (a & !15, (a & 15) as u32);
    let mut previous_views = None;
    let mut written = crate::host::FastSet::default();
    for (k, range) in writes {
        if !written.insert(range.at) {
            // Multiple builds can reuse a BLAS copy in one rehydrate batch.
            // BuildBatch orders AS writes, not these earlier pool dispatches.
            // SAFETY: an open list and the process-lifetime positions pool.
            unsafe { l.list.ResourceBarrier(&[pool_uav_barrier(&copies._pool)]) };
            written.clear();
            written.insert(range.at);
        }
        let job = &jobs[*k];
        let geometries = job.geometries.len() as u32;
        let mut first = 0u32;
        for (g, d) in job.geometries.iter().enumerate() {
            let triangles = triangles_of(d);
            // SAFETY: triangle descriptions (`geometry` makes only those).
            let t = unsafe { d.Anonymous.Triangles };
            let index_size = match t.IndexFormat {
                DXGI_FORMAT_R16_UINT => 2,
                DXGI_FORMAT_R32_UINT => 4,
                _ => 0,
            };
            // (a view nothing reads, where a geometry has no such buffer: the vertices', or the
            // pool's)
            let any = if t.VertexBuffer.StartAddress != 0 { t.VertexBuffer.StartAddress } else { copies.gpu };
            let (vb, vbias) = align(any);
            let (ib, ibias) = align(if index_size != 0 && t.IndexBuffer != 0 { t.IndexBuffer } else { any });
            let (tf, tbias) = align(if t.Transform3x4 != 0 { t.Transform3x4 } else { any });
            let groups = triangles.div_ceil(64).clamp(1, MOST_GROUPS);
            let constants = [
                triangles,
                first,
                g as u32,
                geometries,
                t.VertexFormat.0 as u32,
                t.VertexBuffer.StrideInBytes as u32,
                t.VertexCount,
                vbias,
                index_size,
                ibias,
                u32::from(t.Transform3x4 != 0),
                tbias,
                groups * 64,
                0,
                0,
                0,
            ];
            let output = copies.gpu + range.at;
            let [bind_vb, bind_ib, bind_tf, bind_out] = changed_position_views(&mut previous_views, [vb, ib, tf, output]);
            // SAFETY: an open list; the inputs live while the list holds them (their copies, the
            // call's decode buffer), the pool as long as the process.
            unsafe {
                l.list.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
                if bind_vb {
                    l.list.SetComputeRootShaderResourceView(1, vb);
                }
                if bind_ib {
                    l.list.SetComputeRootShaderResourceView(2, ib);
                }
                if bind_tf {
                    l.list.SetComputeRootShaderResourceView(3, tf);
                }
                if bind_out {
                    l.list.SetComputeRootUnorderedAccessView(4, output);
                }
                l.list.Dispatch(groups, 1, 1);
            }
            first += triangles;
        }
        l.hold(Box::new(range.clone()));
        POS[X_WRITTEN].fetch_add(1, Ordering::Relaxed);
        POS[X_TRIANGLES].fetch_add(u64::from(first), Ordering::Relaxed);
    }
}

fn changed_position_views(previous: &mut Option<[u64; 4]>, current: [u64; 4]) -> [bool; 4] {
    previous.replace(current).map_or([true; 4], |old| std::array::from_fn(|i| old[i] != current[i]))
}

/// Counts (diagnostics) the instances of a top-level build (`described`, as the call read them)
/// whose bottom level has a copy, and those whose bottom level has a host structure without
/// one, by the instance pass's table of (title, host) pairs and the copies' offsets beside it;
/// and those that name no host structure at an address whose structure ended with its memory
/// ([`ENDED`]).
#[cfg(feature = "diagnostics")]
fn count_instances(described: &[[u32; 16]], table: &[u64], offsets: &[u32]) {
    let (mut with, mut without) = (0u64, 0u64);
    let mut unnamed: Vec<u64> = Vec::new();
    for d in described {
        let bottom = u64::from(d[14]) | u64::from(d[15]) << 32;
        if bottom == 0 {
            continue;
        }
        // (the table's title addresses are sorted, as the pass searches them)
        let (mut lo, mut hi) = (0, offsets.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if table[2 * mid] < bottom {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < offsets.len() && table[2 * lo] == bottom {
            if offsets[lo] != NONE {
                with += 1;
            } else {
                without += 1;
            }
        } else {
            unnamed.push(bottom);
        }
    }
    POS[X_WITH].fetch_add(with, Ordering::Relaxed);
    POS[X_WITHOUT].fetch_add(without, Ordering::Relaxed);
    if !unnamed.is_empty() {
        let n = self::with(&ENDED, |e| unnamed.iter().filter(|a| e.contains_key(a)).count());
        C[C_NAMED_ENDED].fetch_add(n as u64, Ordering::Relaxed);
    }
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    }
}

/// A UAV barrier scoped to one resource (`pResource` set), so only that
/// resource's UAV accesses are ordered, unlike [`uav_barrier`]'s global one.
fn resource_uav_barrier(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: the barrier borrows the live resource for its call.
                pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(resource) }),
            }),
        },
        ..uav_barrier()
    }
}

/// One scoped UAV barrier per distinct resource in `resources` (several
/// builds may write ranges of one block resource), in first-seen order.
fn scoped_uav_barriers<'a>(resources: impl IntoIterator<Item = &'a ID3D12Resource>) -> Vec<D3D12_RESOURCE_BARRIER> {
    let mut seen: Vec<*mut core::ffi::c_void> = Vec::new();
    let mut barriers = Vec::new();
    for resource in resources {
        let ptr = resource.as_raw();
        if !seen.contains(&ptr) {
            seen.push(ptr);
            barriers.push(resource_uav_barrier(resource));
        }
    }
    barriers
}

/// [`scoped_uav_barriers`], or the single global UAV barrier when no
/// specific resource is known.
fn uav_barriers_or_global<'a>(resources: impl IntoIterator<Item = &'a ID3D12Resource>) -> Vec<D3D12_RESOURCE_BARRIER> {
    let barriers = scoped_uav_barriers(resources);
    if barriers.is_empty() { vec![uav_barrier()] } else { barriers }
}

/// The UAV barriers that must precede a build whose batch cannot overlap
/// the builds before it: scoped to every build destination (and the
/// layer's scratch) when those resources are all known; global when a
/// build uses the title's scratch, whose resource is not known here.
fn build_barriers(
    resources: &[ID3D12Resource],
    scratch: Option<&ID3D12Resource>,
    title_scratch: bool,
) -> Vec<D3D12_RESOURCE_BARRIER> {
    if title_scratch {
        return vec![uav_barrier()];
    }
    uav_barriers_or_global(resources.iter().chain(scratch))
}

/// Adds `resource` to the distinct build destinations `resources`.
fn collect_build_resource(resources: &mut Vec<ID3D12Resource>, resource: &ID3D12Resource) {
    if resources.iter().all(|r| r.as_raw() != resource.as_raw()) {
        resources.push(resource.clone());
    }
}

fn pool_uav_barrier(pool: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: the barrier borrows the live pool for its call.
                pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(pool) }),
            }),
        },
        ..uav_barrier()
    }
}

/// Deduplicated resources that need a UAV barrier ahead of
/// `CopyRaytracingAccelerationStructure` and its accompanying positions-pool
/// copy dispatch in [`copied`]: always `from`, `dest` when distinct from `from`
/// (ordering against prior reads/writes to a reused destination buffer on the
/// same list), and `pool` when the positions copy dispatch runs (RAW/WAR on
/// `ready.copies._pool`).
fn pre_copy_uav_targets<T: Copy + Eq>(from: T, dest: T, pool: Option<T>) -> ([T; 3], usize) {
    let mut out = [from; 3];
    let mut len = 1;
    if dest != from {
        out[len] = dest;
        len += 1;
    }
    if let Some(p) = pool
        && !out[..len].contains(&p)
    {
        out[len] = p;
        len += 1;
    }
    (out, len)
}

#[cfg(test)]
mod pre_copy_uav_targets_tests {
    #[test]
    fn pre_copy_uav_targets_includes_dest_and_positions_pool_without_duplicates() {
        use super::pre_copy_uav_targets;

        // Distinct AS buffers + positions copy: barriers all three in one batch.
        let (targets, len) = pre_copy_uav_targets(1u32, 2, Some(3));
        assert_eq!(&targets[..len], &[1, 2, 3]);

        // Distinct AS buffers without positions copy: barriers source and destination.
        let (targets, len) = pre_copy_uav_targets(1u32, 2, None);
        assert_eq!(&targets[..len], &[1, 2]);

        // Suballocated source and destination in the same buffer + positions copy: deduplicates AS buffer.
        let (targets, len) = pre_copy_uav_targets(1u32, 1, Some(3));
        assert_eq!(&targets[..len], &[1, 3]);

        // Same AS buffer and no positions copy: single barrier.
        let (targets, len) = pre_copy_uav_targets(1u32, 1, None);
        assert_eq!(&targets[..len], &[1]);
    }
}

// ---- our passes ----

/// A compute pass of ours.
struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Pass {
    fn bind(&self, l: &HostList) {
        // SAFETY: an open list; the objects live as long as the process.
        unsafe {
            l.list.SetComputeRootSignature(&self.root);
            l.list.SetPipelineState(&self.pso);
        }
    }
}

/// Root parameters: `constants` constants at b0, then root SRVs and UAVs from register 0 each.
struct RootShape {
    constants: u32,
    srvs: u32,
    uavs: u32,
}

const DECODE_ROOT: RootShape = RootShape { constants: 5, srvs: 1, uavs: 1 };
const POSITIONS_ROOT: RootShape = RootShape { constants: 4, srvs: 1, uavs: 1 };
/// [`INSTANCES`]: the copies' offsets beside the table (t2), the instance array (u2).
const INSTANCES_ROOT: RootShape = RootShape { constants: 4, srvs: 3, uavs: 3 };
const TRIANGLES_ROOT: RootShape = RootShape { constants: 16, srvs: 3, uavs: 1 };
const COPY_ROOT: RootShape = RootShape { constants: 4, srvs: 0, uavs: 1 };

/// One of our passes, `source` compiled for a root signature of `shape`.
fn pass(device: &ID3D12Device, what: &str, source: &str, shape: &RootShape) -> Option<Pass> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if compiled.is_err() {
        let text = errors.map(|e| {
            // SAFETY: the blob's own bytes.
            let b = unsafe { std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize()) };
            String::from_utf8_lossy(b).into_owned()
        });
        tracing::warn!(what, errors = text.unwrap_or_default(), "host ray tracing: a pass of ours does not compile");
        return None;
    }
    let code = code?;
    let mut params = vec![crate::host::root_param_constants(0, shape.constants)];
    params.extend((0..shape.srvs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, r)));
    params.extend((0..shape.uavs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, r)));
    let root = crate::host::root_signature_from_params(device, &params).ok()?;
    // SAFETY: the blob's own bytes; the root signature outlives the call.
    let pso = unsafe {
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
            ..Default::default()
        })
    };
    match pso {
        Ok(pso) => Some(Pass { root, pso }),
        Err(e) => {
            tracing::warn!(what, error = %e, "host ray tracing: a pass of ours has no pipeline");
            None
        }
    }
}

/// The bytes [`DECODE`] writes for `triangles` triangles, on 256 bytes: 12 a pair.
fn decoded_indices(triangles: u32) -> u64 {
    (u64::from(triangles.div_ceil(2)) * 12).next_multiple_of(256)
}

/// The console's packed index buffer (DXGI format 53) as 16-bit
/// indices (R16_UINT, what the title's prebuilds are told; an index is one of the buffer's
/// 16-bit values), in triangle order, one pair of triangles a thread: the pair's six indices are
/// three whole dwords at 12 bytes a pair, so no two threads write one dword (a store to a
/// `RWByteAddressBuffer` is of dwords). The last pair of an odd count has a second triangle of
/// 0 0 0, past the build's index count. At `bias` bytes into t0: a 12-byte header (dword 0 bits
/// 16:0 the block records, dword 1 the triangle dwords), the 16-byte block records, a dword per
/// triangle (corners in bits 6:0, 13:7, 20:14, block in 31:21), then the 16-bit indices; a
/// block's base in indices is its record's dword 0 bit 14 << 16 | dword 1 bits 15:0. A triangle
/// past the triangle dwords is 0 0 0. `swap`: corners 0 and 2 change places (the geometry's
/// stride bit 15).
const DECODE: &str = r"
cbuffer C : register(b0) { uint triangles; uint swap; uint bias; uint vertex_count; uint ib_bytes; };
ByteAddressBuffer ib : register(t0);
RWByteAddressBuffer outb : register(u0);
uint u16at(uint o) {
    uint a = bias + o;
    uint w = ib.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}
uint3 corners(uint t, uint first, uint words, uint blocks, uint at) {
    if (t >= triangles || t >= words) return uint3(0u, 0u, 0u);
    uint tri = ib.Load(bias + first + 4u * t);
    uint id = tri >> 21;
    if (id >= blocks) return uint3(0u, 0u, 0u);
    uint2 rec = ib.Load2(bias + 12u + 16u * id);
    uint base = (((rec.x >> 14) & 1u) << 16) | (rec.y & 0xFFFFu);
    uint c0 = tri & 0x7Fu;
    uint c1 = (tri >> 7) & 0x7Fu;
    uint c2 = (tri >> 14) & 0x7Fu;
    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
    uint max_c = max(c0, max(c1, c2));
    uint max_off = 2u * (base + max_c);
    uint stream_bytes = ib_bytes - at;
    if (stream_bytes < 4u || (max_off & ~3u) > stream_bytes - 4u) return uint3(0u, 0u, 0u);
    uint3 v = uint3(u16at(at + 2u * (base + c0)), u16at(at + 2u * (base + c1)), u16at(at + 2u * (base + c2)));
    if (v.x >= vertex_count || v.y >= vertex_count || v.z >= vertex_count) {
        return uint3(0u, 0u, 0u);
    }
    return v;
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint p = id.x;
    if (2u * p >= triangles) return;
    uint blocks = ib.Load(bias) & 0x1FFFFu;
    uint words = ib.Load(bias + 4u);
    uint first = 12u + 16u * blocks;
    if (vertex_count == 0u || first > ib_bytes || words > ((ib_bytes - first) >> 2)) {
        outb.Store3(12u * p, uint3(0u, 0u, 0u));
        return;
    }
    uint at = first + 4u * words;
    uint3 a = corners(2u * p, first, words, blocks, at);
    uint3 b = corners(2u * p + 1u, first, words, blocks, at);
    outb.Store3(12u * p, uint3(a.x | (a.y << 16), a.z | (b.x << 16), b.y | (b.z << 16)));
}
";

/// Bytes of vertex format 16's header before the vertex buffer ([`POSITIONS`]).
const HEADER: u64 = 32;

/// [`POSITIONS`] on the CPU, for the report: one vertex (dwords `d0`, `d1`) with its geometry's
/// header (8 dwords).
#[cfg(feature = "diagnostics")]
fn quantised(header: &[u32; 8], d0: u32, d1: u32) -> [f64; 3] {
    let q = [d0 >> 8, ((d1 & 0xFFFF) << 8) | (d0 & 0xFF), d1 >> 16];
    let p: [f32; 3] = std::array::from_fn(|i| q[i] as f32 * f32::from_bits(header[4 + i]) + f32::from_bits(header[i]));
    let p = p.map(f64::from);
    match header[3] {
        0 => [p[2], p[1], p[0]],
        1 => [p[1], p[2], p[0]],
        _ => p,
    }
}

/// The console's vertex format 16, a quantised position of 8 bytes, as the console's builder
/// decodes it (`LeafRehydration` block 404), written as R32G32B32_FLOAT
/// for every vertex of a geometry, one vertex a thread. [`HEADER`] bytes before the vertex
/// buffer (at `bias` bytes into t0): the offset (3 floats) and a mode dword, then the scale (3
/// floats) at -16. A vertex is two dwords d0, d1 at the stride's step: a = d0 bits 31:8, b = d1
/// bits 15:0 << 8 | d0 bits 7:0, c = d1 bits 31:16, as unsigned integers;
/// p = (a, b, c) * scale + offset per component. The mode orders p's components as x, y, z:
/// 0 (p2, p1, p0), 1 (p1, p2, p0), any other (p0, p1, p2).
const POSITIONS: &str = r"
cbuffer C : register(b0) { uint vertices; uint stride; uint bias; uint unused; };
ByteAddressBuffer vb : register(t0);
RWByteAddressBuffer outb : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint v = id.x;
    if (v >= vertices) return;
    uint4 head = vb.Load4(bias);
    float3 offset = asfloat(head.xyz);
    float3 scale = asfloat(vb.Load3(bias + 16u));
    uint2 d = vb.Load2(bias + 32u + stride * v);
    float3 q = float3(float(d.x >> 8), float(((d.y & 0xFFFFu) << 8) | (d.x & 0xFFu)), float(d.y >> 16));
    float3 p = q * scale + offset;
    float3 o = head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
    uint3 u = asuint(o);
    uint3 m = u & 0x7FFFFFFFu;
    // Map NaN, +/-Inf, or |coord| > 1e10 (0x501502F9) to quiet NaN (DXR inactive triangle).
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        u = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    outb.Store3(12u * v, u);
}
";

/// The title's instance descriptions (64 bytes, the bottom level's title address at +56) with
/// that address replaced by its host structure's, found in the table of (title, host) pairs
/// sorted by title address, and with the flags byte (+55) cut to the four D3D12 instance flags
/// (the title's `rt_instance_flags_to_d3d12` can set 0xC0 there, which is no D3D12 flag). An instance whose structure is not there gets mask 0 and no
/// structure (it stays in its place, so instance indices do not move), and is counted.
///
/// Beside the table, a dword an entry (t2), the pool
/// offset of the entry's copy or [`NONE`]; instance i's goes to dword i of the instance array
/// (u2), [`NONE`] for an instance that names no bottom level or one with no host structure.
const INSTANCES: &str = r"
cbuffer C : register(b0) { uint count; uint entries; uint bias; uint unused; };
ByteAddressBuffer src : register(t0);
ByteAddressBuffer table : register(t1);
RWByteAddressBuffer outb : register(u0);
RWByteAddressBuffer misses : register(u1);
ByteAddressBuffer copies : register(t2);
RWByteAddressBuffer arrayb : register(u2);
bool before(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= count) return;
    uint at = bias + 64u * i;
    uint4 d0 = src.Load4(at);
    uint4 d1 = src.Load4(at + 16u);
    uint4 d2 = src.Load4(at + 32u);
    uint4 d3 = src.Load4(at + 48u);
    // Of the flags byte only the four D3D12 instance flags: the title's can hold 0xC0.
    d3.y &= 0x0FFFFFFFu;
    uint2 blas = d3.zw;
    uint copy = 4294967295u;
    if (blas.x != 0u || blas.y != 0u) {
        uint lo = 0u;
        uint hi = entries;
        while (lo < hi) {
            uint mid = (lo + hi) / 2u;
            if (before(table.Load2(16u * mid), blas)) lo = mid + 1u; else hi = mid;
        }
        bool found = false;
        uint2 found_gpu = uint2(0u, 0u);
        if (lo < entries) {
            uint4 entry = table.Load4(16u * lo);
            found = entry.x == blas.x && entry.y == blas.y;
            found_gpu = entry.zw;
        }
        if (found) {
            d3.zw = found_gpu;
            copy = copies.Load(4u * lo);
        } else {
            d3.x &= 0x00FFFFFFu;
            d3.zw = uint2(0u, 0u);
            uint was;
            misses.InterlockedAdd(0, 1u, was);
        }
    }
    outb.Store4(64u * i, d0);
    outb.Store4(64u * i + 16u, d1);
    outb.Store4(64u * i + 32u, d2);
    outb.Store4(64u * i + 48u, d3);
    arrayb.Store(4u * i, copy);
}
";

/// A bottom level's copy of its triangles' positions ([`Range`]), one geometry a dispatch,
/// from the inputs its build reads: vertices at `vbias` bytes into t0 (stride, count, the DXGI
/// format the build takes: the decoded format 16 is R32G32B32_FLOAT), indices at `ibias` into
/// t1 (2 or 4 bytes; 0: none, the vertices in threes), the Transform3x4 at `tbias` into t2
/// (when `transform`), into u0 from the range's start. A vertex is decoded as D3D12 reads it:
/// UNORM n / (2^b - 1), SNORM max(n / (2^(b-1) - 1), -1), a two-component format's z 0, a
/// fourth component not read. An index past the vertices reads the last vertex (a root view
/// has no bounds). Thread 0 writes the geometry's dword of the header (and the first
/// geometry's the count, the last's the total); the threads step by `threads`.
const TRIANGLES: &str = r"
cbuffer C : register(b0) {
    uint triangles; uint first; uint geometry; uint geometries;
    uint format; uint stride; uint vertices; uint vbias;
    uint index_size; uint ibias; uint transform; uint tbias;
    uint threads; uint unused0; uint unused1; uint unused2;
};
ByteAddressBuffer vb : register(t0);
ByteAddressBuffer ib : register(t1);
ByteAddressBuffer tf : register(t2);
RWByteAddressBuffer outb : register(u0);
uint byte_at(uint a) { return (vb.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xFFu; }
uint half_at(uint a) { return (vb.Load(a & ~3u) >> ((a & 2u) * 8u)) & 0xFFFFu; }
// Three consecutive halfwords always touch exactly two aligned dwords.
// Keep both addresses in 32-bit byte arithmetic, as in the scalar loads.
uint3 halves3(uint a, uint lo, uint hi) {
    return (a & 2u) == 0u
        ? uint3(lo & 0xFFFFu, lo >> 16u, hi & 0xFFFFu)
        : uint3(lo >> 16u, hi & 0xFFFFu, hi >> 16u);
}
float unorm16(uint h) { return float(h) / 65535.0; }
float snorm16(uint h) { return max(float(asint(h << 16u) >> 16) / 32767.0, -1.0); }
float unorm8(uint b) { return float(b) / 255.0; }
float snorm8(uint b) { return max(float(asint(b << 24u) >> 24) / 127.0, -1.0); }
float3 vertex(uint v) {
    uint a = vbias + stride * min(v, vertices - 1u);
    if (format == 6u) return asfloat(vb.Load3(a));
    if (format == 10u || format == 13u || format == 11u) {
        uint aligned = a & ~3u;
        uint3 h = halves3(a, vb.Load(aligned), vb.Load(aligned + 4u));
        if (format == 10u) return f16tof32(h);
        if (format == 13u) return float3(snorm16(h.x), snorm16(h.y), snorm16(h.z));
        return float3(unorm16(h.x), unorm16(h.y), unorm16(h.z));
    }
    if (format == 34u) return float3(f16tof32(uint2(half_at(a), half_at(a + 2u))), 0.0);
    if (format == 37u) return float3(snorm16(half_at(a)), snorm16(half_at(a + 2u)), 0.0);
    if (format == 35u) return float3(unorm16(half_at(a)), unorm16(half_at(a + 2u)), 0.0);
    if (format == 24u) {
        uint w = vb.Load(a);
        return float3(float(w & 0x3FFu), float((w >> 10) & 0x3FFu), float((w >> 20) & 0x3FFu)) / 1023.0;
    }
    if (format == 28u) return float3(unorm8(byte_at(a)), unorm8(byte_at(a + 1u)), unorm8(byte_at(a + 2u)));
    if (format == 31u) return float3(snorm8(byte_at(a)), snorm8(byte_at(a + 1u)), snorm8(byte_at(a + 2u)));
    if (format == 49u) return float3(unorm8(byte_at(a)), unorm8(byte_at(a + 1u)), 0.0);
    if (format == 51u) return float3(snorm8(byte_at(a)), snorm8(byte_at(a + 1u)), 0.0);
    return float3(0.0, 0.0, 0.0);
}
uint3 indices_of(uint k) {
    if (index_size == 0u) return uint3(k, k + 1u, k + 2u);
    if (index_size == 2u) {
        uint a = ibias + 2u * k;
        uint aligned = a & ~3u;
        return halves3(a, ib.Load(aligned), ib.Load(aligned + 4u));
    }
    uint start = ibias + 4u * k;
    return uint3(ib.Load(start), ib.Load(start + 4u), ib.Load(start + 8u));
}
float3 placed(float3 p, float4 r0, float4 r1, float4 r2) {
    if (transform == 0u) return p;
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x == 0u) {
        if (geometry == 0u) outb.Store(0u, geometries);
        outb.Store(4u + 4u * geometry, first);
        if (geometry + 1u == geometries) outb.Store(8u + 4u * geometry, first + triangles);
    }
    float4 r0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r2 = float4(0.0, 0.0, 0.0, 0.0);
    if (transform != 0u && id.x < triangles) {
        r0 = asfloat(tf.Load4(tbias));
        r1 = asfloat(tf.Load4(tbias + 16u));
        r2 = asfloat(tf.Load4(tbias + 32u));
    }
    uint area = 4u * (geometries + 2u);
    for (uint t = id.x; t < triangles; t += threads) {
        uint3 idx = indices_of(3u * t);
        float3 p0 = placed(vertex(idx.x), r0, r1, r2);
        float3 p1 = placed(vertex(idx.y), r0, r1, r2);
        float3 p2 = placed(vertex(idx.z), r0, r1, r2);
        uint at = area + 36u * (first + t);
        outb.Store3(at, asuint(p0));
        outb.Store3(at + 12u, asuint(p1));
        outb.Store3(at + 24u, asuint(p2));
    }
}
";

/// A range of the pool copied to another: `quads` 16-byte units from byte `source` to byte
/// `dest` of u0, the threads stepping by `threads`.
const COPY: &str = r"
cbuffer C : register(b0) { uint source; uint dest; uint quads; uint threads; };
RWByteAddressBuffer pool : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    for (uint q = id.x; q < quads; q += threads) {
        pool.Store4(dest + 16u * q, pool.Load4(source + 16u * q));
    }
}
";

// ---- what the report says of the structures the committed hits' samples name ----

/// A bottom level's geometry as the host built it.
#[cfg(feature = "diagnostics")]
#[derive(Clone)]
struct Geometry {
    vertex_format: u32,
    stride: u64,
    vertices: u32,
    /// The host's (a packed buffer: R16 after the decode).
    index_format: u32,
    indices: u32,
    transform: bool,
    /// From the title's packed format 53, decoded.
    packed: bool,
    /// From the title's quantised vertex format 16, decoded.
    quantised: bool,
    opaque: bool,
    source: Source,
}

/// Where a geometry's triangles are in title memory, as its build named them: what the report
/// needs to read one triangle again.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Source {
    vertices_at: u64,
    indices_at: u64,
    /// 0: none.
    transform_at: u64,
    /// The low 15 bits, as the build masks it (bit 15 is `swap`).
    stride: u64,
    vertex_format: u32,
    /// The title's: 0 none, 57 R16, 42 R32, 53 packed.
    index_format: u32,
    /// Packed indices: corners 0 and 2 change places.
    swap: bool,
    vertices: u32,
    indices: u32,
}

/// How a bottom level's host structure was last made, and its geometries.
#[cfg(feature = "diagnostics")]
struct Made {
    how: String,
    geometries: Vec<Geometry>,
}

#[cfg(feature = "diagnostics")]
static MADE: Mutex<Option<HashMap<u64, Made>>> = Mutex::new(None);
/// Title addresses whose structure ended with its memory ([`released`]) and where none was
/// made since ([`put`]): an instance that names one ([`count_instances`]) is the title naming a
/// prebuilt structure after its resource's memory was taken back.
#[cfg(feature = "diagnostics")]
static ENDED: Mutex<Option<HashMap<u64, ()>>> = Mutex::new(None);
/// Top levels by title address: the instance descriptions as each of their last
/// [`KEPT_BUILDS`] builds read them, the last first. A top level is built every frame from
/// another instance list, so a sample's instance is looked for by its ID among these. The
/// samples are the first lanes after the report before cleared them, so their build is a
/// whole report interval back: about 65 frames in one run (a report every 5 s at 13 frames a
/// second), one build of a top level a frame.
#[cfg(feature = "diagnostics")]
static TOPS: Mutex<Option<HashMap<u64, std::collections::VecDeque<Arc<Vec<[u32; 16]>>>>>> = Mutex::new(None);
#[cfg(feature = "diagnostics")]
const KEPT_BUILDS: usize = 192;
/// The top level last bound to each (program, structure view).
#[cfg(feature = "diagnostics")]
static BOUND_TOPS: Mutex<Option<HashMap<(usize, u32), u64>>> = Mutex::new(None);

/// Opaque bits of rehydrated leaves, by [`leaf_flags`]:
/// structures read, their leaves, leaves whose opaque bit is set, leaves opaque whose geometry
/// is not, leaves not opaque whose geometry is, leaves naming a geometry past the call's,
/// structures not readable, structures whose leaf arrays lie in a buffer the card owns.
#[cfg(feature = "diagnostics")]
const L_STRUCTURES: usize = 0;
#[cfg(feature = "diagnostics")]
const L_LEAVES: usize = 1;
#[cfg(feature = "diagnostics")]
const L_OPAQUE: usize = 2;
#[cfg(feature = "diagnostics")]
const L_LEAF_ONLY: usize = 3;
#[cfg(feature = "diagnostics")]
const L_GEOMETRY_ONLY: usize = 4;
#[cfg(feature = "diagnostics")]
const L_NO_GEOMETRY: usize = 5;
#[cfg(feature = "diagnostics")]
const L_UNREADABLE: usize = 6;
#[cfg(feature = "diagnostics")]
const L_TAKEN: usize = 7;
/// [`L_STRUCTURES`].. since the last report (the report takes them) and since the start.
#[cfg(feature = "diagnostics")]
static LEAVES: [[AtomicU64; 8]; 2] = [const { [const { AtomicU64::new(0) }; 8] }; 2];
/// One line for each of the first [`MISMATCHED_KEPT`] structures with a leaf whose opaque bit
/// differs from its geometry's flag, and how many of them the report has said.
#[cfg(feature = "diagnostics")]
static MISMATCHED: Mutex<(Vec<String>, usize)> = Mutex::new((Vec::new(), 0));
#[cfg(feature = "diagnostics")]
const MISMATCHED_KEPT: usize = 8;
/// A leaf count above this is taken as a header misread.
#[cfg(feature = "diagnostics")]
const MOST_LEAVES: u32 = 1 << 22;

/// Counts the opaque bits of the leaves of the dehydrated source of the rehydrate description
/// at `desc` (the `i`th of its call; `cpu` the call's array of header CPU addresses, or 0)
/// against `job`'s geometries' flags as the host build takes them (`D3D12_RAYTRACING_GEOMETRY_
/// FLAG_OPAQUE`, [`geometry`]). The console's `LeafRehydration` stores each leaf's flags byte
/// as its node's flags, and its bit 0 is the node's opaque bit.
/// Where the DLL's Rehydrate takes them: the header at
/// `cpu[i]`, else at the source (desc +0x20); its +0xC the leaf count, its +0x34 the offset of
/// the leaf arrays from the source. Leaves in groups of 2048: group g's arrays at source +
/// [+0x34] + g * 0x20000, for n leaves: the geometry index (24 bits) of leaf l at 3l, its
/// flags byte at 3n + l. Read with [`peek`]'s reader: the report's reads, not the layer's.
#[cfg(feature = "diagnostics")]
fn leaf_flags(job: &Job, desc: u64, cpu: u64, i: u64) {
    let add = |k: usize, v: u64| {
        for c in &LEAVES {
            c[k].fetch_add(v, Ordering::Relaxed);
        }
    };
    let taken = |at: u64, len: usize| crate::regions::touches_taken(at as usize, len);
    let geometry_opaque: Vec<bool> = job.geometries.iter().map(|g| g.Flags.0 & 1 != 0).collect();
    let source = peek::<u64>(desc + 0x20).unwrap_or(0);
    let header = if cpu != 0 { peek::<u64>(cpu + 8 * i).unwrap_or(0) } else { source };
    if header != 0 && taken(header, 0x38) {
        add(L_TAKEN, 1);
        return;
    }
    let Some(h) = peek::<[u32; 14]>(header) else {
        add(L_UNREADABLE, 1);
        return;
    };
    let (leaves, base) = (h[3], h[13]);
    if source == 0 || leaves > MOST_LEAVES {
        add(L_UNREADABLE, 1);
        return;
    }
    let mut bytes = Vec::new();
    let (mut opaque, mut leaf_only, mut geometry_only, mut none) = (0u64, 0u64, 0u64, 0u64);
    for g in 0..leaves.div_ceil(2048) {
        let n = (leaves - g * 2048).min(2048) as usize;
        let at = source + u64::from(base) + u64::from(g) * 0x20000;
        if taken(at, 4 * n) {
            add(L_TAKEN, 1);
            return;
        }
        bytes.resize(4 * n, 0);
        if !crate::host::read_title(at as *const u8, &mut bytes) {
            add(L_UNREADABLE, 1);
            return;
        }
        for l in 0..n {
            let geometry = u32::from_le_bytes([bytes[3 * l], bytes[3 * l + 1], bytes[3 * l + 2], 0]);
            let leaf = bytes[3 * n + l] & 1 != 0;
            opaque += u64::from(leaf);
            match geometry_opaque.get(geometry as usize) {
                None => none += 1,
                Some(&g) if g != leaf => {
                    if leaf {
                        leaf_only += 1;
                    } else {
                        geometry_only += 1;
                    }
                }
                Some(_) => {}
            }
        }
    }
    add(L_STRUCTURES, 1);
    add(L_LEAVES, u64::from(leaves));
    add(L_OPAQUE, opaque);
    add(L_LEAF_ONLY, leaf_only);
    add(L_GEOMETRY_ONLY, geometry_only);
    add(L_NO_GEOMETRY, none);
    if leaf_only + geometry_only > 0 {
        let mut m = MISMATCHED.lock().unwrap_or_else(|e| e.into_inner());
        if m.0.len() < MISMATCHED_KEPT {
            m.0.push(format!(
                "    structure {:#x}: {} geometries ({} opaque), {leaves} leaves ({opaque} opaque), {} differ from their \
                 geometry's flag: {leaf_only} leaf opaque and geometry not, {geometry_only} geometry opaque and leaf \
                 not; {none} name no geometry",
                job.dest,
                geometry_opaque.len(),
                geometry_opaque.iter().filter(|&&o| o).count(),
                leaf_only + geometry_only,
            ));
        }
    }
}

/// `f` on one of the maps above (taken after [`map`]'s lock where both are held).
#[cfg(feature = "diagnostics")]
fn with<K, V, R>(m: &Mutex<Option<HashMap<K, V>>>, f: impl FnOnce(&mut HashMap<K, V>) -> R) -> R {
    f(m.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new))
}

/// The samples of the committed hits of site `n` (ordinal, a site with a candidate body; `k`
/// its view's place in program `program`, `label` its name in the report) as report lines,
/// from the counts buffer's mapping `counts` (whose sample count it clears). Under each hit:
/// the instance it names, found by its ID among the kept top-level builds ([`find`]), and its
/// triangle checked against title memory ([`check`]); then what the layer knows of each
/// instance found.
#[cfg(feature = "diagnostics")]
fn samples(counts: *mut u32, program: usize, hash: u64, n: usize, k: usize, label: &str) -> Vec<String> {
    use larp_shader::emit::sites::{SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT, SITE_SAMPLES};
    if n as u32 >= SAMPLE_SITES {
        return Vec::new();
    }
    let area = (SAMPLES_AT + n as u32 * SITE_SAMPLES) as usize;
    // SAFETY: the mapping holds COUNT_DWORDS dwords, the site's area among them.
    let dword = |i: usize| unsafe { counts.add(i).read_volatile() };
    let f = |w: u32| f32::from_bits(w);
    let bound = with(&BOUND_TOPS, |m| m.get(&(program, k as u32)).copied());
    let mut lines = Vec::new();
    // The instances found, with the geometry the sample names.
    let mut named: Vec<(Found, u32)> = Vec::new();
    let first = area + 1;
    let seen = dword(area);
    let records = seen.min(SAMPLES_KEPT) as usize;
    if seen > 0 {
        lines.push(format!("    {hash:016x} {label}, committed hit: {seen} lanes, the first {records}:"));
    }
    for r in 0..records {
        let w: Vec<u32> = (0..SAMPLE_DWORDS as usize).map(|i| dword(first + r * SAMPLE_DWORDS as usize + i)).collect();
        lines.push(format!(
            "      origin ({}, {}, {}) direction ({}, {}, {}) t min {} t max {}; query: t {} instance index {} ID {} \
             geometry {} primitive {} {} face",
            f(w[0]),
            f(w[1]),
            f(w[2]),
            f(w[3]),
            f(w[4]),
            f(w[5]),
            f(w[6]),
            f(w[7]),
            f(w[8]),
            w[9],
            w[10],
            w[11],
            w[12],
            if w[13] != 0 { "front" } else { "back" }
        ));
        let (index, id, geometry) = (w[9], w[10], w[11]);
        let Some(found) = find(bound, index, id) else {
            lines.push(format!("        instance index {index} ID {id}: no kept build of a top level has that ID at that index"));
            continue;
        };
        lines.push(format!("        instance index {index} ID {id}: {}; {}", found.at(), check(&found, &w)));
        if !named.iter().any(|(n, g)| n.top == found.top && n.back == found.back && n.index == index && *g == geometry) {
            named.push((found, geometry));
        }
    }
    // (a count of 0 again: the next lanes are kept)
    // SAFETY: as above.
    unsafe { counts.add(area).write_volatile(0) };
    if named.is_empty() {
        return lines;
    }
    lines.push(match bound {
        Some(top) => format!("      top level last bound to this view: {top:#x}"),
        None => "      (no top level bound to this site's view is known)".to_owned(),
    });
    for (found, geometry) in named {
        let d = found.d;
        let bottom = u64::from(d[14]) | u64::from(d[15]) << 32;
        let rows: Vec<String> = (0..3)
            .map(|r| format!("({}, {}, {}, {})", f(d[4 * r]), f(d[4 * r + 1]), f(d[4 * r + 2]), f(d[4 * r + 3])))
            .collect();
        lines.push(format!(
            "      instance {} ({}): transform {}; ID {} mask {:#x} contribution {} flags {:#x}; bottom level {bottom:#x}",
            found.index,
            found.at(),
            rows.join(" "),
            d[12] & 0xFF_FFFF,
            d[12] >> 24,
            d[13] & 0xFF_FFFF,
            d[13] >> 24,
        ));
        let Some(m) = with(&MADE, |m| m.get(&bottom).map(|m| (m.how.clone(), m.geometries.clone()))) else {
            lines.push("        bottom level: no host structure is known at that address".to_owned());
            continue;
        };
        let m = Made { how: m.0, geometries: m.1 };
        let g = match m.geometries.get(geometry as usize) {
            Some(g) => format!(
                "geometry {geometry}: vertex format {}{} stride {} vertices {}, index format {}{} indices {}, {}, {}; in \
                 title memory: vertices at {:#x}, indices at {:#x} (format {}{}), transform {}",
                g.vertex_format,
                if g.quantised { " (decoded from the quantised format 16)" } else { "" },
                g.stride,
                g.vertices,
                g.index_format,
                if g.packed { " (decoded from the packed format)" } else { "" },
                g.indices,
                if g.transform { "a Transform3x4" } else { "no transform" },
                if g.opaque { "opaque" } else { "not opaque" },
                g.source.vertices_at,
                g.source.indices_at,
                g.source.index_format,
                if g.source.swap { ", corners 0 and 2 swapped" } else { "" },
                if g.source.transform_at != 0 { format!("at {:#x}", g.source.transform_at) } else { "none".to_owned() },
            ),
            None => format!("geometry {geometry}: not among them"),
        };
        lines.push(format!("        bottom level: {}, {} geometries; {g}", m.how, m.geometries.len()));
    }
    lines
}

/// A sample's instance as a kept top-level build describes it.
#[cfg(feature = "diagnostics")]
struct Found {
    top: u64,
    /// Builds before the top level's last (0: the last).
    back: usize,
    /// Of the top level's kept builds, those with the sample's ID at that index.
    with_id: usize,
    /// Those all describe the instance alike, so which of them the sample saw does not matter.
    alike: bool,
    kept: usize,
    index: u32,
    /// The top level is the one last bound to the sample's view.
    bound: bool,
    /// The instance's description as that build read it.
    d: [u32; 16],
}

#[cfg(feature = "diagnostics")]
impl Found {
    /// Which build it is, for the report.
    fn at(&self) -> String {
        format!(
            "{} of top level {:#x}{} ({} of its {} kept builds have that ID there{})",
            if self.back == 0 { "the last build".to_owned() } else { format!("{} builds before the last", self.back) },
            self.top,
            if self.bound { "" } else { ", not the one last bound to this view" },
            self.with_id,
            self.kept,
            if self.with_id < 2 {
                ""
            } else if self.alike {
                ", all with the same description"
            } else {
                ", not all with the same description"
            },
        )
    }
}

/// The latest kept build with instance ID `id` at instance index `index`: among the builds of
/// the top level last bound to the view (`bound`) first, then among the other top levels'.
#[cfg(feature = "diagnostics")]
fn find(bound: Option<u64>, index: u32, id: u32) -> Option<Found> {
    with(&TOPS, |m| {
        let mut others: Vec<u64> = m.keys().copied().filter(|&t| Some(t) != bound).collect();
        others.sort_unstable();
        bound.into_iter().chain(others).find_map(|top| {
            let builds = m.get(&top)?;
            let at = |b: &Arc<Vec<[u32; 16]>>| b.get(index as usize).filter(|d| d[12] & 0xFF_FFFF == id).copied();
            let (back, d) = builds.iter().enumerate().find_map(|(i, b)| at(b).map(|d| (i, d)))?;
            Some(Found {
                top,
                back,
                with_id: builds.iter().filter(|b| at(*b).is_some()).count(),
                alike: builds.iter().filter_map(at).all(|other| other == d),
                kept: builds.len(),
                index,
                bound: Some(top) == bound,
                d,
            })
        })
    })
}

/// A query hit's triangle (sample record `w`) read from title memory, placed by its geometry's
/// Transform3x4 and by the found instance's transform, and the sample's ray intersected with
/// it on the CPU in double precision, beside the query's t and face. Title memory now is not
/// necessarily what the build read (a structure may have been rebuilt since, or its buffers
/// reused); the bottom level's geometries are those of its last build.
#[cfg(feature = "diagnostics")]
fn check(found: &Found, w: &[u32]) -> String {
    let f = |i: usize| f64::from(f32::from_bits(w[i]));
    let (geometry, primitive) = (w[11], w[12]);
    let bottom = u64::from(found.d[14]) | u64::from(found.d[15]) << 32;
    let source = with(&MADE, |m| m.get(&bottom).map(|m| m.geometries.get(geometry as usize).map(|g| g.source)));
    let source = match source {
        None => return format!("triangle: no host structure is known at the bottom level's address {bottom:#x}"),
        Some(None) => return format!("triangle: geometry {geometry} is not among the bottom level's"),
        Some(Some(s)) => s,
    };
    let (indices, v) = match triangle(&source, primitive) {
        Ok(t) => t,
        Err(e) => return format!("triangle (geometry {geometry} primitive {primitive}): {e}"),
    };
    let instance: [f64; 12] = std::array::from_fn(|i| f64::from(f32::from_bits(found.d[i])));
    let world = v.map(|p| apply(&instance, p));
    let (o, d, t_min, t_max) = ([f(0), f(1), f(2)], [f(3), f(4), f(5)], f(6), f(7));
    let cpu = match intersect(o, d, world) {
        None => "no intersection".to_owned(),
        Some((t, b1, b2, clockwise)) => {
            // D3D12 decides the face in object space: an instance transform that mirrors does
            // not turn it round; the instance flag TRIANGLE_FRONT_COUNTERCLOCKWISE (0x2) does.
            let front = clockwise ^ (det3(&instance) < 0.0) ^ (found.d[13] >> 24 & 2 != 0);
            format!(
                "t {t:.6}{} (barycentrics {b1:.4}, {b2:.4}) {} face",
                if t < t_min || t > t_max { ", outside t min..t max" } else { "" },
                if front { "front" } else { "back" }
            )
        }
    };
    let p = |p: [f64; 3]| format!("({:.4}, {:.4}, {:.4})", p[0], p[1], p[2]);
    format!(
        "triangle (geometry {geometry} primitive {primitive}, indices {} {} {}; world-space vertices from title memory \
         as it holds them now) {} {} {}; CPU: {cpu}; query: t {} {} face",
        indices[0],
        indices[1],
        indices[2],
        p(world[0]),
        p(world[1]),
        p(world[2]),
        f32::from_bits(w[8]),
        if w[13] != 0 { "front" } else { "back" },
    )
}

/// Reads a `T` of title memory for the report, with no count of a read inside a buffer the
/// card owns: the count is of the layer's reads, and this one is the report's.
#[cfg(feature = "diagnostics")]
fn peek<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_title(at as *const u8, bytes).then_some(v)
}

/// Triangle `p` of a geometry from title memory: its three indices and its vertices in the
/// bottom level's space (the geometry's Transform3x4 applied), or what failed.
#[cfg(feature = "diagnostics")]
fn triangle(s: &Source, p: u32) -> Result<([u32; 3], [[f64; 3]; 3]), String> {
    let triangles = if s.index_format == 0 { s.vertices / 3 } else { s.indices / 3 };
    if p >= triangles {
        return Err(format!("primitive {p} is past the geometry's {triangles} triangles"));
    }
    let unreadable = |at: u64| format!("indices at {at:#x} not readable");
    let i: [u32; 3] = match s.index_format {
        0 => [3 * p, 3 * p + 1, 3 * p + 2],
        57 => {
            let at = s.indices_at + 6 * u64::from(p);
            peek::<[u16; 3]>(at).ok_or_else(|| unreadable(at))?.map(u32::from)
        }
        42 => {
            let at = s.indices_at + 12 * u64::from(p);
            peek::<[u32; 3]>(at).ok_or_else(|| unreadable(at))?
        }
        53 => packed(s, p)?,
        other => return Err(format!("index format {other} not decoded")),
    };
    if component(s.vertex_format).is_none() {
        return Err(format!("vertex format {} not decoded", s.vertex_format));
    }
    // Format 16: its header, before the vertices ([`POSITIONS`]).
    let header = if s.vertex_format == 16 {
        let at = s.vertices_at.saturating_sub(HEADER);
        Some(peek::<[u32; 8]>(at).ok_or_else(|| format!("the format 16 header at {at:#x} not readable"))?)
    } else {
        None
    };
    let mut v = [[0.0; 3]; 3];
    for (c, &x) in i.iter().enumerate() {
        if x >= s.vertices {
            return Err(format!("indices {i:?}: {x} is past the geometry's {} vertices", s.vertices));
        }
        let at = s.vertices_at + s.stride * u64::from(x);
        let mut b = [0u8; 12];
        if at == 0 || !crate::host::read_title(at as *const u8, &mut b[..vertex_bytes(s.vertex_format) as usize]) {
            return Err(format!("indices {i:?}: vertex {x} at {at:#x} not readable"));
        }
        v[c] = match &header {
            Some(h) => {
                let d = |k: usize| u32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]);
                quantised(h, d(0), d(1))
            }
            None => position(s.vertex_format, &b)
                .ok_or_else(|| format!("vertex format {} not decoded", s.vertex_format))?,
        };
    }
    if s.transform_at != 0 {
        let t = peek::<[f32; 12]>(s.transform_at)
            .ok_or_else(|| format!("the Transform3x4 at {:#x} not readable", s.transform_at))?;
        let m = t.map(f64::from);
        v = v.map(|x| apply(&m, x));
    }
    Ok((i, v))
}

/// Triangle `p` of a packed index buffer (format 53) from title memory, decoded as [`DECODE`]
/// decodes it, with the corner swap.
#[cfg(feature = "diagnostics")]
fn packed(s: &Source, p: u32) -> Result<[u32; 3], String> {
    let ib = s.indices_at;
    let unreadable = |at: u64| format!("packed indices: {at:#x} not readable");
    let [head, words] = peek::<[u32; 2]>(ib).ok_or_else(|| unreadable(ib))?;
    if p >= words {
        return Err(format!(
            "primitive {p} is past the packed buffer's {words} triangle dwords (decoded as 0 0 0, an inactive triangle)"
        ));
    }
    let first = ib + 12 + 16 * u64::from(head & 0x1_FFFF);
    let tri_at = first + 4 * u64::from(p);
    let tri = peek::<u32>(tri_at).ok_or_else(|| unreadable(tri_at))?;
    let record_at = ib + 12 + 16 * u64::from(tri >> 21);
    let record = peek::<[u32; 2]>(record_at).ok_or_else(|| unreadable(record_at))?;
    let base = u64::from((((record[0] >> 14) & 1) << 16) | (record[1] & 0xFFFF));
    let at = first + 4 * u64::from(words);
    let mut c = [tri & 0x7F, (tri >> 7) & 0x7F, (tri >> 14) & 0x7F];
    if s.swap {
        c.swap(0, 2);
    }
    let mut i = [0u32; 3];
    for (k, corner) in c.into_iter().enumerate() {
        let a = at + 2 * (base + u64::from(corner));
        i[k] = u32::from(peek::<u16>(a).ok_or_else(|| unreadable(a))?);
    }
    Ok(i)
}

/// A vertex position of a format [`component`] takes but 16 ([`quantised`]), from its bytes: x,
/// y, z, with D3D12's third component 0 for a two-component format (a fourth is not read).
#[cfg(feature = "diagnostics")]
fn position(format: u32, b: &[u8; 12]) -> Option<[f64; 3]> {
    let u16at = |i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let float = |i: usize| f64::from(f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]));
    let float16 = |i: usize| half(u16at(i));
    let unorm16 = |i: usize| f64::from(u16at(i)) / 65535.0;
    let snorm16 = |i: usize| (f64::from(u16at(i) as i16) / 32767.0).max(-1.0);
    let unorm8 = |i: usize| f64::from(b[i]) / 255.0;
    let snorm8 = |i: usize| (f64::from(b[i] as i8) / 127.0).max(-1.0);
    let (n, c): (usize, &dyn Fn(usize) -> f64) = match format {
        6 => (3, &float),
        10 => (3, &float16),
        34 => (2, &float16),
        13 => (3, &snorm16),
        37 => (2, &snorm16),
        11 => (3, &unorm16),
        35 => (2, &unorm16),
        28 => (3, &unorm8),
        49 => (2, &unorm8),
        31 => (3, &snorm8),
        51 => (2, &snorm8),
        24 => {
            let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            return Some([0, 10, 20].map(|s| f64::from((w >> s) & 0x3FF) / 1023.0));
        }
        _ => return None,
    };
    Some(std::array::from_fn(|i| if i < n { c(i) } else { 0.0 }))
}

/// An IEEE half.
#[cfg(feature = "diagnostics")]
fn half(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((h >> 10) & 0x1F);
    let mantissa = f64::from(h & 0x3FF);
    sign * match exponent {
        0 => mantissa * 2f64.powi(-24),
        31 if mantissa == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1.0 + mantissa / 1024.0) * 2f64.powi(e - 15),
    }
}

/// A 3x4 row-major affine transform applied to `p`.
#[cfg(feature = "diagnostics")]
fn apply(m: &[f64; 12], p: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3])
}

/// The determinant of a 3x4 transform's 3x3 part.
#[cfg(feature = "diagnostics")]
fn det3(m: &[f64; 12]) -> f64 {
    dot([m[0], m[1], m[2]], cross([m[4], m[5], m[6]], [m[8], m[9], m[10]]))
}

#[cfg(feature = "diagnostics")]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(feature = "diagnostics")]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(feature = "diagnostics")]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The ray `o + t d` against triangle `v` (Moller-Trumbore): t, the barycentrics of vertices
/// 1 and 2, and whether the corners run clockwise seen along the ray (D3D12's front face, in
/// its left-handed space, before the instance's flags); `None` where the ray's line passes
/// outside the triangle or along its plane.
#[cfg(feature = "diagnostics")]
fn intersect(o: [f64; 3], d: [f64; 3], v: [[f64; 3]; 3]) -> Option<(f64, f64, f64, bool)> {
    let (e1, e2) = (sub(v[1], v[0]), sub(v[2], v[0]));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det == 0.0 {
        return None;
    }
    let s = sub(o, v[0]);
    let b1 = dot(s, p) / det;
    let q = cross(s, e1);
    let b2 = dot(d, q) / det;
    if !(0.0..=1.0).contains(&b1) || b2 < 0.0 || b1 + b2 > 1.0 {
        return None;
    }
    // det = -d . (e1 x e2): positive when the corners run clockwise seen along d.
    Some((dot(e2, q) / det, b1, b2, det > 0.0))
}

// ---- the report ----

/// The positions' line of the report: the pool, the copies and arrays in
/// it, what was written, and what a replacement that reads positions counted
/// ([`POSITION_COUNTS_AT`], `delta` the counts buffer's dwords since the last report).
#[cfg(feature = "diagnostics")]
fn positions_report(frames: f64, delta: &[u32]) {
    let x: Vec<u64> = POS.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
    let per = |i: usize| x[i] as f64 / frames;
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let Some((size, used, most, copies, copy_bytes, triangles, arrays, array_bytes)) = ranges()
        .as_ref()
        .map(|p| (p.size, p.used, p.most, p.copies, p.copy_bytes, p.triangles, p.arrays, p.array_bytes))
    else {
        return;
    };
    let d = |i: u32| delta.get((POSITION_COUNTS_AT + i) as usize).copied().unwrap_or(0);
    let blocks: Vec<String> = ["site 1", "sites 2 and 5", "site 3", "sites 4 and 6"]
        .iter()
        .enumerate()
        .map(|(b, name)| {
            let b = 3 * b as u32;
            format!(
                "{name}: lanes {:.0}, with positions {:.0}, normals of length 0 {:.0}",
                f64::from(d(b)) / frames,
                f64::from(d(b + 1)) / frames,
                f64::from(d(b + 2)) / frames
            )
        })
        .collect();
    tracing::debug!(
        "  host ray tracing, vertex positions: pool {:.0} MB, {:.1} MB in use, at most {:.1} \
         MB; copies alive {copies} ({:.1} MB, {triangles} triangles), instance arrays alive {arrays} ({:.2} MB); per \
         frame: copies written {:.2} (in their own range again {:.2}) with {:.0} triangles, copies of a copy {:.2}, \
         copies refused (no room) {:.2}, instance arrays written {:.2}, arrays refused (no room: no host top level) \
         {:.2}, arrays made anew at another place for a top level that had one {:.2} (must be 0); instances whose bottom level has a copy {:.1}, whose bottom level has a host structure without one \
         {:.1}; read by replacements, lanes per frame: {}; at the facing test {:.0}, passing it {:.0}",
        mb(size),
        mb(used),
        mb(most),
        mb(copy_bytes),
        mb(array_bytes),
        per(X_WRITTEN),
        per(X_IN_PLACE),
        per(X_TRIANGLES),
        per(X_COPIED),
        per(X_REFUSED),
        per(X_ARRAYS),
        per(X_ARRAYS_REFUSED),
        per(X_ARRAYS_MOVED),
        per(X_WITH),
        per(X_WITHOUT),
        blocks.join("; "),
        f64::from(d(12)) / frames,
        f64::from(d(13)) / frames,
    );
}

/// Counter values at the last report: the sites' cells, instance misses.
#[cfg(feature = "diagnostics")]
static LAST: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// The title's failed allocations of structure memory at the last report.
#[cfg(feature = "diagnostics")]
static FAILURES_SEEN: AtomicU64 = AtomicU64::new(0);

/// The report's lines (diagnostics): what the hooks built, refused and bound, and the counts
/// of the sites with a candidate body.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    let c: Vec<u64> = C.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
    let pc: Vec<Vec<u64>> = P.iter().map(|p| p.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect()).collect();
    let declared = std::mem::take(&mut *DECLARED.lock().unwrap_or_else(|e| e.into_inner()));
    let per = |i: usize| c[i] as f64 / frames;
    let tier = TIER.load(Ordering::Relaxed);
    let Some(ready) = made() else {
        tracing::debug!(
            "  host ray tracing: not running (builder hooked {}, tier {}.{}); prebuilds answered by the console \
             library per frame {:.2}",
            crate::bvh::hooked(),
            tier / 10,
            tier % 10,
            per(C_PREBUILD_CONSOLE),
        );
        return;
    };
    let (alive, bytes, tops) = map_read().as_ref().map_or((0, 0, 0), |m| {
        (m.len(), m.values().map(|s| s.size).sum::<u64>(), m.values().filter(|s| s.top).count())
    });
    let refused: Vec<String> = Refusal::ALL
        .iter()
        .enumerate()
        .filter(|(i, _)| c[C_REFUSED + i] > 0)
        .map(|(i, r)| format!("{} {:.2}", r.name(), per(C_REFUSED + i)))
        .collect();
    // SAFETY: the counts buffer's mapping, COUNTS_DWORDS dwords; shaders add to it while it
    // is read (a count may be one behind).
    let now: Vec<u32> = unsafe {
        std::slice::from_raw_parts(ready.counts_data as *const u32, COUNTS_DWORDS as usize).to_vec()
    };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.len() != now.len() {
        *last = vec![0; now.len()];
    }
    let delta: Vec<u32> = now.iter().zip(last.iter()).map(|(n, l)| n.wrapping_sub(*l)).collect();
    *last = now;
    let misses = delta[larp_shader::emit::sites::RT_COUNTS as usize];
    let leaves: Vec<u64> = LEAVES[0].iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
    let all: Vec<u64> = LEAVES[1].iter().map(|v| v.load(Ordering::Relaxed)).collect();
    let lp = |k: usize| format!("{:.1} ({})", leaves[k] as f64 / frames, all[k]);
    tracing::debug!(
        "  host ray tracing (tier {}.{}), per frame: builds {:.2}, updates {:.2}, top-level builds \
         {:.2} (the table of the bottom levels made again {:.2} times), rehydrates {:.2}, copies {:.2}, rehydrates in the range of the structure they replace {:.2}, packed index buffers decoded {:.2}, quantised \
         (format 16) geometries decoded {:.2} with {:.0} vertices; updates without a structure (full builds) {:.2}, \
         copies without a source {:.2}; refused: {}; instances naming no host structure {:.1}; structures alive \
         {alive} ({tops} top levels), {:.1} MB; the layer's scratch (rehydrates) at most {:.1} MB a call; frees {:.2} of a structure, {:.2} \
         of other memory; no buffer {:.2}, not one of our lists {:.2}; rehydrated leaves' opaque bit against \
         their geometry's flag, per frame (since the start): structures read {}, leaves {}, opaque {}, differing \
         {} of which leaf opaque and geometry not {} and geometry opaque and leaf not {}, naming no geometry {}; \
         structures not read: unreadable {}, in a buffer the card owns {}, decoder dispatches saved per frame {:.2}",
        tier / 10,
        tier % 10,
        per(C_BUILDS),
        per(C_UPDATES),
        per(C_TOPS),
        TABLES.swap(0, Ordering::Relaxed) as f64 / frames,
        per(C_REHYDRATES),
        per(C_COPIES),
        per(C_IN_PLACE),
        per(C_DECODED),
        per(C_POSITIONS),
        per(C_POSITION_VERTICES),
        per(C_UPDATE_WITHOUT),
        per(C_COPY_WITHOUT),
        if refused.is_empty() { "none".to_owned() } else { refused.join(", ") },
        f64::from(misses) / frames,
        bytes as f64 / (1 << 20) as f64,
        SCRATCH_MOST.load(Ordering::Relaxed) as f64 / (1 << 20) as f64,
        per(C_FREED),
        per(C_FREED_OTHER),
        per(C_NO_MEMORY),
        per(C_NO_LIST),
        lp(L_STRUCTURES),
        lp(L_LEAVES),
        lp(L_OPAQUE),
        format!(
            "{:.1} ({})",
            (leaves[L_LEAF_ONLY] + leaves[L_GEOMETRY_ONLY]) as f64 / frames,
            all[L_LEAF_ONLY] + all[L_GEOMETRY_ONLY]
        ),
        lp(L_LEAF_ONLY),
        lp(L_GEOMETRY_ONLY),
        lp(L_NO_GEOMETRY),
        lp(L_UNREADABLE),
        lp(L_TAKEN),
        DECODES_REUSED.swap(0, Ordering::Relaxed) as f64 / frames,
    );
    {
        let (leases, leased, slabs, slab_bytes, own) = slab_counts();
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        tracing::debug!(
            "  host ray tracing, prebuilt structures (rehydrated, ended with their memory): ranges held {leases} ({:.1} MB) \
             in {slabs} buffers of the layer's ({:.1} MB; of them {own} of one structure); per frame: buffers made \
             {:.2}, released {:.2}; structures ended with their memory {:.2} (of them in no such buffer {:.2}); \
             rehydrates at an address where a structure stands {:.2}; instances of top-level builds naming a \
             structure ended with its memory {:.2} (must be 0)",
            mb(leased),
            mb(slab_bytes),
            per(C_SLABS_MADE),
            per(C_SLABS_RELEASED),
            per(C_ENDED_WITH_MEMORY),
            per(C_ENDED_UNLEASED),
            per(C_REHYDRATE_OVER),
            per(C_NAMED_ENDED),
        );
    }
    {
        let t: [u64; 3] = std::array::from_fn(|i| TRANSFORM_CHECK[i].swap(0, Ordering::Relaxed));
        let check = format!(
            "checked at the list's submission: the same as at the call {:.1}, changed since the call {:.1} (must be \
             0), not readable {:.1}",
            t[T_SAME] as f64 / frames,
            t[T_CHANGED] as f64 / frames,
            t[T_UNREADABLE] as f64 / frames
        );
        tracing::debug!(
            "  host ray tracing, geometry transforms per frame: {:.1} put in the lists' upload memory as the title's \
             bytes at its build and rehydrate calls ({:.1} KB); {check}",
            per(C_TRANSFORMS),
            per(C_TRANSFORMS) * 48.0 / 1024.0,
        );
    }
    let [host_slots, empty_slots, retired, run, unready, dispatches, none_shown] = heap_counts();
    tracing::debug!(
        "  host ray tracing: structures in view-heap slots (since the start): slots showing a host top level \
         {host_slots}, the empty one {empty_slots}; made while the host side was not ready {unready}; remakes after \
         a build retired {retired}, run {run}; dispatches of programs that pick structures from the heap \
         {dispatches}, with no slot showing one {none_shown}"
    );
    {
        let mut unbuilt = std::mem::take(&mut *UNBUILT.lock().unwrap_or_else(|e| e.into_inner()));
        unbuilt.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let walks = {
            let text: Vec<String> = unbuilt.iter().map(|u| format!("{} {:.2}", u.0, u.1 as f64 / frames)).collect();
            if text.is_empty() { "none".to_owned() } else { text.join(", ") }
        };
        let mb = |i: usize| c[i] as f64 / (1 << 20) as f64;
        tracing::debug!(
            "  host ray tracing, the title's calls per frame: builds {:.2}, rehydrates {:.2}, copies {:.2}; \
             compaction copies {:.2} \
             ({:.2} MB compacted to {:.2} MB over these frames), compaction copies made as clones: source without \
             ALLOW_COMPACTION {:.2}, kept whole {:.2}, its compacted size not read back yet {:.2}; updates of a structure whose update \
             before left another compacted size than its build's {:.2} (taken to be 0); copies of another mode {:.2}; the \
             title's asks for a compacted size {:.2}, given (copied into its readback) {:.2}, not given: structure \
             without ALLOW_COMPACTION {:.2}, no post-build buffer {:.2}, destination with no copy the title reads \
             {:.2}, the rest (no host structure built) {:.2}; asks of another type {:.2}; dispatches of programs \
             that walk the console's structures, which nothing builds: {}",
            per(C_CALL_BUILDS),
            per(C_CALL_REHYDRATES),
            per(C_CALL_COPIES),
            per(C_COMPACTED),
            mb(C_COMPACTED_FROM),
            mb(C_COMPACTED_TO),
            per(C_COMPACT_UNFLAGGED),
            per(C_COMPACT_WHOLE),
            per(C_COMPACT_UNREAD),
            per(C_UPDATE_RESIZED),
            per(C_COPY_OTHER_MODE),
            per(C_POST_ASKED),
            per(C_POST_GIVEN),
            per(C_POST_UNFLAGGED),
            per(C_POST_NO_BUFFER),
            per(C_POST_NO_COPY),
            c[C_POST_ASKED]
                .saturating_sub(c[C_POST_GIVEN] + c[C_POST_UNFLAGGED] + c[C_POST_NO_BUFFER] + c[C_POST_NO_COPY])
                as f64
                / frames,
            per(C_POST_OTHER_TYPE),
            walks,
        );
    }
    {
        let zero: Vec<String> = Refusal::ALL
            .iter()
            .enumerate()
            .filter(|(i, _)| c[C_PREBUILD_ZERO + i] > 0)
            .map(|(i, r)| format!("{} {:.2}", r.name(), per(C_PREBUILD_ZERO + i)))
            .collect();
        tracing::debug!(
            "  host ray tracing, the title's prebuilds per frame: answered with the host's sizes, bottom levels \
             {:.2}, top levels {:.2}; answered 0 (the title allocates and builds nothing): {}; by the console \
             library {:.2}; with a stream description {:.2}",
            per(C_PREBUILD_BOTTOM),
            per(C_PREBUILD_TOP),
            if zero.is_empty() { "none".to_owned() } else { zero.join(", ") },
            per(C_PREBUILD_CONSOLE),
            per(C_PREBUILD_STREAM),
        );
    }
    {
        let (arena, arena_bytes, other, other_bytes) = block_counts();
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let failed = crate::bvh::alloc_failures();
        let failed_delta = failed.map(|n| n.saturating_sub(FAILURES_SEEN.swap(n, Ordering::Relaxed)));
        tracing::debug!(
            "  host ray tracing, the title's structure memory (host buffers named by their card address): blocks \
             alive, the arena's {arena} ({:.1} MB), the others' (top levels, cube, quad) {other} ({:.1} MB); per \
             frame: blocks made {:.2}, released {:.2}, made by the title's function for want of a buffer {:.2}; \
             builds and copies refused: the host's size larger than the range the title gave {:.2} (must be 0), at an \
             address in no range the title handed out {:.2}; frees of an address neither a range of the arena nor \
             a block {:.2}; structure buffers kept aside for meeting streamed memory's range {:.2}, met it when it \
             was reserved {} (must be 0); the title's failed allocations {}; builds refused for their scratch in \
             the title's buffer: none named {:.2}, not memory the card owns {:.2}, smaller than the host's need \
             {:.2}, a host address not on 256 bytes {:.2} (all must be 0)",
            mb(arena_bytes),
            mb(other_bytes),
            per(C_BLOCKS_MADE),
            per(C_BLOCKS_RELEASED),
            per(C_BLOCKS_TITLE),
            per(C_LARGER),
            per(C_UNPLACED),
            per(C_FREED_NEITHER),
            per(C_ASIDE),
            MET_AT_OPEN.load(Ordering::Relaxed),
            match (failed, failed_delta) {
                (Some(n), Some(d)) => format!("{:.2} per frame ({n} since the start)", d as f64 / frames),
                _ => "not known for this build".to_owned(),
            },
            per(C_SCRATCH_NONE),
            per(C_SCRATCH_NOT_OWNED),
            per(C_SCRATCH_SHORT),
            per(C_SCRATCH_UNALIGNED),
        );
    }
    for (class, what) in [(Class::Positions, "the positions' pool"), (Class::Structures, "blocks of the title's structure memory")] {
        let n = crate::sparse::counts(class);
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        tracing::debug!(
            "  host ray tracing, {what} as reserved buffers mapped where they are used (tiled resources tier {}): \
             reserved buffers alive {} ({:.1} MB reserved, {:.1} MB with memory, {} chunks mapped); per frame: \
             chunks mapped {:.2}, unmapped {:.2}; since the start: spans refused for want of heap memory {} (must \
             be 0), buffers made whole in place of reserved ones {}",
            n.tier,
            n.buffers,
            mb(n.reserved),
            mb(n.held),
            n.mapped,
            n.maps as f64 / frames,
            n.unmaps as f64 / frames,
            n.refused,
            n.whole,
        );
    }
    positions_report(frames, &delta);
    {
        let mut m = MISMATCHED.lock().unwrap_or_else(|e| e.into_inner());
        let said = m.1;
        if m.0.len() > said {
            tracing::debug!(
                "  host ray tracing, rehydrated structures whose leaves' opaque bit differs from their geometry's \
                 flag (the first {MISMATCHED_KEPT}):\n{}",
                m.0[said..].join("\n")
            );
            m.1 = m.0.len();
        }
    }
    // Per program: its bindings, then each site's agreement.
    let mut programs = Vec::new();
    let mut examples: Vec<String> = Vec::new();
    for (k, n) in pc.iter().enumerate() {
        let Some(hash) = larp_shader::emit::sites::program_hash(k) else { break };
        let mut sites = Vec::new();
        for s in 0..larp_shader::emit::sites::sites_listed() {
            let Some((h, site, of, entry)) = larp_shader::emit::sites::counter_site(s) else { break };
            if h != hash {
                continue;
            }
            // Numbered from 1, as the design numbers them, with the entry offset.
            let label = format!("site {} of {of} (E {entry:#x})", site + 1);
            let cell = |i: usize| delta.get(4 * s + i).copied().unwrap_or(0);
            // (a site without a candidate body counts nothing)
            if !larp_shader::emit::sites::has_body(s) {
                continue;
            }
            // The structure slot the site's view is bound at (`structure` keys by it).
            let view = larp_shader::emit::sites::view_slot(s as u32).unwrap_or(0) as usize;
            // (lanes traced, candidates, commits, committed hits)
            let lanes = cell(0);
            if lanes == 0 {
                continue;
            }
            let per = |i: usize| f64::from(cell(i)) / f64::from(lanes);
            sites.push(format!(
                "{label} (candidate body): {lanes} lanes traced, {} candidates ({:.2} per lane), {} commits ({:.2} per lane), committed hits {:.2}%",
                cell(1),
                per(1),
                cell(2),
                per(2),
                100.0 * per(3)
            ));
            examples.extend(samples(ready.counts_data as *mut u32, k, hash, s, view, &label));
        }
        if n.iter().all(|&v| v == 0) && sites.is_empty() {
            continue;
        }
        let per = |i: usize| n[i] as f64 / frames;
        programs.push(format!(
            "{hash:016x}: structure views bound to a host top level {:.2}, to the empty one {:.2}, dispatches \
             dropped before the host side was ready {:.2}, bound with its walks {:.2}; sites with a candidate \
             body (lanes over these frames): {}",
            per(P_BOUND_HOST),
            per(P_BOUND_EMPTY),
            per(P_DROPPED),
            per(P_WALKS_BOUND),
            if sites.is_empty() { "none".to_owned() } else { sites.join("; ") }
        ));
    }
    for (hash, n) in &declared {
        let per = |i: usize| n[i] as f64 / frames;
        programs.push(format!(
            "{hash}: (a replacement with declared structure views) structure views bound to a host top level \
             {:.2}, to the empty one {:.2}, dispatches dropped before the host side was ready {:.2}",
            per(P_BOUND_HOST),
            per(P_BOUND_EMPTY),
            per(P_DROPPED),
        ));
    }
    tracing::debug!(
        "  host ray tracing, query programs per frame: {}",
        if programs.is_empty() { "none".to_owned() } else { programs.join(" | ") }
    );
    if !examples.is_empty() {
        tracing::debug!("  host ray tracing, committed hits' samples (lanes since the last report):\n{}", examples.join("\n"));
    }
}

/// Checks whether an existing structure `(top, updatable, build_flags, geom_sig)` can legally be
/// updated in place with `PERFORM_UPDATE` (`flags` and `geom_sig`; larp #5464).
#[inline]
fn update_compatible(existing: (bool, bool, u32, u64), top: bool, flags: u32, geom_sig: u64) -> bool {
    // The host-specific compaction rule is applied in `resolved_build_flags`.
    let mask = !(PERFORM_UPDATE | ALLOW_COMPACTION);
    existing.0 == top && existing.1 && (existing.2 & mask) == (flags & mask) && existing.3 == geom_sig
}

/// Stable signature of an RT structure's geometry/instance layout for validating in-place
/// `PERFORM_UPDATE` compatibility (larp #5464).
fn geom_signature(top: bool, count: u32, geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    top.hash(&mut h);
    count.hash(&mut h);
    if !top {
        geometries.len().hash(&mut h);
        for d in geometries {
            d.Type.0.hash(&mut h);
            d.Flags.0.hash(&mut h);
            if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: `d.Type` is `D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES`.
                let t = unsafe { d.Anonymous.Triangles };
                t.VertexFormat.0.hash(&mut h);
                t.VertexCount.hash(&mut h);
                t.IndexFormat.0.hash(&mut h);
                t.IndexCount.hash(&mut h);
                (t.Transform3x4 != 0).hash(&mut h);
            } else if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS {
                // SAFETY: `d.Type` is `D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS`.
                let a = unsafe { d.Anonymous.AABBs };
                a.AABBCount.hash(&mut h);
            }
        }
    }
    h.finish()
}

#[cfg(test)]
mod meshlet_bounds_tests {
    #[test]
    fn decode_and_positions_shaders_compile() {
        use super::{D3DCompile, DECODE, ID3DBlob, PCSTR, POSITIONS, s};

        for (name, src) in [("DECODE", DECODE), ("POSITIONS", POSITIONS)] {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            // SAFETY: static source string and entry/target literals live for the call.
            let res = unsafe {
                D3DCompile(
                    src.as_ptr().cast(),
                    src.len(),
                    PCSTR::null(),
                    None,
                    None,
                    s!("main"),
                    s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    Some(&mut errors),
                )
            };
            assert!(res.is_ok(), "{name} shader failed to compile: {res:?}");
            let blob = code.expect("compiled DXBC blob");
            // SAFETY: valid COM blob returned by D3DCompile.
            assert!(unsafe { blob.GetBufferSize() } > 0);
        }
    }

    #[test]
    fn decode_and_positions_enforce_bounds_and_nan_sanitize_on_gpu() {
        use super::{DECODE, DECODE_ROOT, POSITIONS, POSITIONS_ROOT, Pass, pass};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

        let Some(host) = crate::host::host() else {
            eprintln!("skipped: no host GPU here");
            return;
        };
        let decode = pass(&host.device, "test decode", DECODE, &DECODE_ROOT)
            .expect("DECODE PSO");
        let positions = pass(&host.device, "test positions", POSITIONS, &POSITIONS_ROOT)
            .expect("POSITIONS PSO");

        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        // SAFETY: standalone D3D12 objects created on the live host device for this test.
        let (queue, alloc, list, fence): (
            ID3D12CommandQueue,
            ID3D12CommandAllocator,
            ID3D12GraphicsCommandList,
            ID3D12Fence,
        ) = unsafe {
            let q = host.device.CreateCommandQueue(&queue_desc).unwrap();
            let a = host
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let l: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None)
                .unwrap();
            l.Close().unwrap();
            let f = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            (q, a, l, f)
        };

        let make_buf = |heap_type: D3D12_HEAP_TYPE,
                        size: u64,
                        flags: D3D12_RESOURCE_FLAGS,
                        state: D3D12_RESOURCE_STATES|
         -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid buffer creation parameters.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                    .unwrap();
            }
            out.unwrap()
        };

        let mut fence_val = 0u64;
        let mut dispatch = |p: &Pass, srvs: u32, input: &[u8], constants: &[u32], out_len: usize| -> Vec<u8> {
            let in_size = input.len().max(256) as u64;
            let out_size = out_len.max(256) as u64;
            let upload = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                in_size,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let poison = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                out_size,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let output = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                out_size,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let readback = make_buf(
                D3D12_HEAP_TYPE_READBACK,
                out_size,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            // SAFETY: mapped CPU pointers match buffer sizes; command list submitted and awaited before readback.
            unsafe {
                let mut ptr = std::ptr::null_mut();
                upload.Map(0, None, Some(&mut ptr)).unwrap();
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, in_size as usize);
                std::ptr::copy_nonoverlapping(input.as_ptr(), ptr.cast::<u8>(), input.len());
                upload.Unmap(0, None);

                let mut pptr = std::ptr::null_mut();
                poison.Map(0, None, Some(&mut pptr)).unwrap();
                std::ptr::write_bytes(pptr.cast::<u8>(), 0xEE, out_size as usize);
                poison.Unmap(0, None);

                alloc.Reset().unwrap();
                list.Reset(&alloc, Some(&p.pso)).unwrap();
                list.CopyBufferRegion(&output, 0, &poison, 0, out_size);
                list.ResourceBarrier(&[crate::host::transition(
                    &output,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                list.SetComputeRootSignature(&p.root);
                list.SetComputeRoot32BitConstants(
                    0,
                    constants.len() as u32,
                    constants.as_ptr().cast(),
                    0,
                );
                for slot in 1..=srvs {
                    list.SetComputeRootShaderResourceView(slot, upload.GetGPUVirtualAddress());
                }
                list.SetComputeRootUnorderedAccessView(srvs + 1, output.GetGPUVirtualAddress());
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[crate::host::transition(
                    &output,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&readback, 0, &output, 0, out_size);
                list.Close().unwrap();

                let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
                queue.ExecuteCommandLists(&[Some(cmd)]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).unwrap();
                while fence.GetCompletedValue() < fence_val {
                    std::thread::yield_now();
                }

                let mut rptr = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut rptr)).unwrap();
                let mut res = vec![0u8; out_len];
                std::ptr::copy_nonoverlapping(rptr.cast::<u8>(), res.as_mut_ptr(), out_len);
                readback.Unmap(0, None);
                res
            }
        };
        let mut run_pass = |p: &Pass, input: &[u8], constants: &[u32], out_len: usize| {
            dispatch(p, 1, input, constants, out_len)
        };
        let run_decode = |run: &mut dyn FnMut(&Pass, &[u8], &[u32], usize) -> Vec<u8>,
                          ib: &[u8],
                          ib_bytes: u32,
                          bias: u32,
                          triangles: u32,
                          swap: bool,
                          vertex_count: u32|
         -> Vec<u16> {
            let bytes = run(
                &decode,
                ib,
                &[triangles, u32::from(swap), bias, vertex_count, ib_bytes],
                12,
            );
            bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        };

        let pack_tri = |block: u32, c0: u32, c1: u32, c2: u32| -> u32 {
            (block << 21) | (c2 << 14) | (c1 << 7) | c0
        };
        let build_meshlet = |bias: usize,
                             blocks: u32,
                             words: u32,
                             base: u32,
                             tris: &[u32],
                             indices: &[u16]|
         -> (Vec<u8>, u32) {
            let mut buf = vec![0u8; bias];
            buf.extend_from_slice(&blocks.to_le_bytes());
            buf.extend_from_slice(&words.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            // 16-byte block record: dword0 bit14 = base>>16, dword1 low16 = base & 0xFFFF.
            let r0 = ((base >> 16) & 1) << 14;
            let r1 = base & 0xFFFF;
            buf.extend_from_slice(&r0.to_le_bytes());
            buf.extend_from_slice(&r1.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            for &t in tris {
                buf.extend_from_slice(&t.to_le_bytes());
            }
            for &idx in indices {
                buf.extend_from_slice(&idx.to_le_bytes());
            }
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
            let ib_bytes = (buf.len() - bias) as u32;
            // Append non-zero sentinel indices past ib_bytes so an unchecked OOB read
            // would decode non-zero values rather than zeros.
            for sentinel in 1u16..=64 {
                buf.extend_from_slice(&sentinel.to_le_bytes());
            }
            (buf, ib_bytes)
        };

        // 1. Valid 2-triangle decode with bias=4, both unswapped and swapped.
        let tris = [pack_tri(0, 0, 1, 2), pack_tri(0, 1, 2, 3)];
        let (valid_buf, valid_len) = build_meshlet(4, 1, 2, 0, &tris, &[10, 20, 30, 40]);
        assert_eq!(
            run_decode(&mut run_pass, &valid_buf, valid_len, 4, 2, false, 50),
            vec![10, 20, 30, 20, 30, 40]
        );
        assert_eq!(
            run_decode(&mut run_pass, &valid_buf, valid_len, 4, 2, true, 50),
            vec![30, 20, 10, 40, 30, 20]
        );

        // 2. Hostile header: blocks exceeds ib_bytes.
        let (hostile_blocks, hb_len) = build_meshlet(0, 1000, 2, 0, &tris, &[10, 20, 30, 40]);
        assert_eq!(
            run_decode(&mut run_pass, &hostile_blocks, hb_len, 0, 2, false, 50),
            vec![0; 6]
        );

        // 3. Hostile header: words = u32::MAX (overflows 4 * words without subtraction check).
        let (hostile_overflow, ho_len) =
            build_meshlet(0, 1, u32::MAX, 0, &tris, &[10, 20, 30, 40]);
        assert_eq!(
            run_decode(&mut run_pass, &hostile_overflow, ho_len, 0, 2, false, 50),
            vec![0; 6]
        );

        // 4. Hostile header: words fits u32 multiply but exceeds ib_bytes.
        let (hostile_words, hw_len) = build_meshlet(0, 1, 64, 0, &tris, &[10, 20, 30, 40]);
        assert_eq!(
            run_decode(&mut run_pass, &hostile_words, hw_len, 0, 2, false, 50),
            vec![0; 6]
        );

        // 5. Hostile block base pointing past ib_bytes into trailing sentinel indices.
        let (hostile_base, base_len) = build_meshlet(0, 1, 2, 16, &tris, &[10, 20, 30, 40]);
        assert_eq!(
            run_decode(&mut run_pass, &hostile_base, base_len, 0, 2, false, 50),
            vec![0; 6]
        );

        // 6. Hostile triangle referencing block id >= blocks.
        let bad_id_tris = [pack_tri(1, 0, 1, 2), pack_tri(0, 1, 2, 3)];
        let (bad_id_buf, bad_id_len) = build_meshlet(0, 1, 2, 0, &bad_id_tris, &[10, 20, 30, 40]);
        assert_eq!(
            run_decode(&mut run_pass, &bad_id_buf, bad_id_len, 0, 2, false, 50),
            vec![0, 0, 0, 20, 30, 40]
        );

        // 7. VertexCount guard: index 40 >= 35 turns tri 1 degenerate; vertex_count == 0 turns all degenerate.
        assert_eq!(
            run_decode(&mut run_pass, &valid_buf, valid_len, 4, 2, false, 35),
            vec![10, 20, 30, 0, 0, 0]
        );
        assert_eq!(
            run_decode(&mut run_pass, &valid_buf, valid_len, 4, 2, false, 0),
            vec![0; 6]
        );

        // 8. Truncated header (ib_bytes < 12).
        assert_eq!(
            run_decode(&mut run_pass, &valid_buf, 8, 4, 2, false, 50),
            vec![0; 6]
        );
        // 9. POSITIONS sanitization: finite passes through; NaN, Inf, and |coord| > 1e10 map to quiet NaN.
        let build_pos = |offset: [f32; 3], scale: [f32; 3]| -> Vec<u8> {
            let mut b = Vec::with_capacity(40);
            for f in offset {
                b.extend_from_slice(&f.to_le_bytes());
            }
            b.extend_from_slice(&2u32.to_le_bytes()); // mode 2: identity xyz
            for f in scale {
                b.extend_from_slice(&f.to_le_bytes());
            }
            b.extend_from_slice(&0u32.to_le_bytes());
            // Vertex 0: q = (1, 1, 1) -> d0 = (1<<8) | 1, d1 = 1<<16.
            b.extend_from_slice(&((1u32 << 8) | 1u32).to_le_bytes());
            b.extend_from_slice(&(1u32 << 16).to_le_bytes());
            b
        };
        let to_u32s = |bytes: Vec<u8>| -> Vec<u32> {
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let ok_pos = to_u32s(run_pass(
            &positions,
            &build_pos([1.0, 2.0, 3.0], [0.5, 0.5, 0.5]),
            &[1, 8, 0, 0],
            12,
        ));
        assert_eq!(
            ok_pos,
            vec![1.5f32.to_bits(), 2.5f32.to_bits(), 3.5f32.to_bits()]
        );
        for bad_offset in [
            [f32::NAN, 0.0, 0.0],
            [0.0, f32::INFINITY, 0.0],
            [0.0, 0.0, -2.0e10],
        ] {
            let out = to_u32s(run_pass(
                &positions,
                &build_pos(bad_offset, [1.0, 1.0, 1.0]),
                &[1, 8, 0, 0],
                12,
            ));
            assert_eq!(out, vec![0x7FC0_0000; 3], "failed to sanitize {bad_offset:?}");
        }

        // TRIANGLES reads the index and vertex streams through aliased root SRVs.
        // The two triangles alternate halfword alignment. Poison the unused fourth
        // component and include an out-of-range index (clamped to the last vertex).
        use super::{TRIANGLES, TRIANGLES_ROOT};
        let triangles = pass(&host.device, "test triangle copies", TRIANGLES, &TRIANGLES_ROOT).expect("TRIANGLES PSO");
        for (format, one) in [(10, 0x3c00u16), (11, 0xffff), (13, 0x7fff)] {
            for (vbias, ibias, index_size) in [(0, 0, 2), (2, 2, 2), (2, 4, 4), (0, 0, 0)] {
                let mut input = [0xa5u8; 96];
                let mut expected = vec![1, 0, 2];
                let order = if index_size == 0 { [0, 1, 2, 3, 4, 5] } else { [6, 4, 5, 4, 65535, 6] };
                for (i, index) in order.into_iter().enumerate() {
                    let at = ibias + i * index_size;
                    input[at..at + index_size].copy_from_slice(&u32::to_le_bytes(index)[..index_size]);
                    for axis in 0..3 {
                        let v = index.min(7) as usize;
                        let on = v & (1 << axis) != 0;
                        let offset = vbias + 8 * v + 2 * axis;
                        let component = if on { one } else { 0 };
                        input[offset..offset + 2].copy_from_slice(&component.to_le_bytes());
                        expected.push(if on { 1.0f32.to_bits() } else { 0 });
                    }
                }
                let constants = [
                    2, 0, 0, 1, format, 8, 8, vbias as u32, index_size as u32, ibias as u32, 0, 0, 64, 0, 0, 0,
                ];
                let actual = dispatch(&triangles, TRIANGLES_ROOT.srvs, &input, &constants, expected.len() * 4);
                assert_eq!(to_u32s(actual), expected, "format {format}, biases {vbias}/{ibias}, indices {index_size}");
            }
        }
    }
}
#[cfg(test)]
mod triangles_shader_tests {
    use super::*;

    #[test]
    fn triangles_shader_hoists_transform_loads_and_compiles() {
        let loop_pos = TRIANGLES.find("for (uint t = id.x;").expect("triangle loop present");
        let (before_loop, in_loop) = TRIANGLES.split_at(loop_pos);
        assert!(before_loop.contains("if (transform != 0u && id.x < triangles)"));
        assert_eq!(before_loop.matches("tf.Load4(").count(), 3);
        assert_eq!(in_loop.matches("tf.Load4(").count(), 0);

        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: static source string and entry/target literals live for the call.
        let res = unsafe {
            D3DCompile(
                TRIANGLES.as_ptr().cast(),
                TRIANGLES.len(),
                PCSTR::null(),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        assert!(res.is_ok(), "TRIANGLES shader failed to compile: {res:?}");
        let blob = code.expect("compiled DXBC blob");
        // SAFETY: valid COM blob returned by D3DCompile.
        assert!(unsafe { blob.GetBufferSize() } > 0);
    }

    #[test]
    fn update_compatible_rejects_flag_and_geometry_mismatches() {
        let make_tri = |vcount, icount, ifmt, transform, flags| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: flags,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: transform,
                    IndexFormat: ifmt,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: icount,
                    VertexCount: vcount,
                    IndexBuffer: 0,
                    VertexBuffer: Default::default(),
                },
            },
        };

        let base_geom = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let sig_base = geom_signature(false, 1, &base_geom);
        let existing = (false, true, 0x05, sig_base);

        assert!(update_compatible(existing, false, 0x25, sig_base));
        assert!(update_compatible((false, true, 0x07, sig_base), false, 0x25, sig_base));
        assert!(!update_compatible(existing, false, 0x29, sig_base));
        assert!(!update_compatible(existing, true, 0x25, sig_base));
        assert!(!update_compatible((false, false, 0x05, sig_base), false, 0x25, sig_base));

        let diff_vcount = [make_tri(101, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let diff_icount = [make_tri(100, 303, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let diff_ifmt = [make_tri(100, 300, DXGI_FORMAT_R32_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let diff_xform = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0x1000, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let uploaded = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0x8000, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        assert_eq!(geom_signature(false, 1, &diff_xform), geom_signature(false, 1, &uploaded));
        let diff_gflag = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_NONE)];
        for alt in [&diff_vcount, &diff_icount, &diff_ifmt, &diff_xform, &diff_gflag] {
            assert!(!update_compatible(existing, false, 0x25, geom_signature(false, 1, alt)));
        }

        let tlas_sig_10 = geom_signature(true, 10, &[]);
        let tlas_sig_11 = geom_signature(true, 11, &[]);
        assert!(update_compatible((true, true, 0x01, tlas_sig_10), true, 0x21, tlas_sig_10));
        assert!(!update_compatible((true, true, 0x01, tlas_sig_10), true, 0x21, tlas_sig_11));
    }

    #[test]
    #[ignore = "hardware GPU crash reproducer for NVIDIA/vkd3d-proton RTAS + multi-queue hangs"]
    fn rtas_and_queue_hang_repro() {
        use std::time::Instant;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_1;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("factory");
            let mut chosen: Option<IDXGIAdapter1> = None;
            let mut idx = 0u32;
            while let Ok(adapter) = factory.EnumAdapters1(idx) {
                idx += 1;
                if let Ok(desc) = adapter.GetDesc1() {
                    if desc.VendorId == 0x10DE {
                        chosen = Some(adapter);
                        break;
                    }
                }
            }
            let adapter = chosen.expect("NVIDIA adapter");
            let mut device_opt: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_1, &mut device_opt).expect("D3D12CreateDevice");
            let device = device_opt.expect("device");
            let device5: ID3D12Device5 = device.cast().expect("ID3D12Device5");
            let device3: ID3D12Device3 = device.cast().expect("ID3D12Device3");

            let mk_queue = |ty| -> ID3D12CommandQueue {
                device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: ty,
                        ..Default::default()
                    })
                    .expect("queue")
            };
            let gfx_q = mk_queue(D3D12_COMMAND_LIST_TYPE_DIRECT);
            let cmp_q = mk_queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
            let cpy_q = mk_queue(D3D12_COMMAND_LIST_TYPE_COPY);

            let mk_buf = |heap_ty, size: u64, flags, state| -> ID3D12Resource {
                let mut res: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: heap_ty,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: size.max(256),
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut res,
                    )
                    .expect("buffer");
                res.unwrap()
            };

            // Upload 64 triangles (192 vertices)
            let verts_bytes = (192 * 12) as u64;
            let vb = mk_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                verts_bytes,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let mut ptr = std::ptr::null_mut();
            vb.Map(0, None, Some(&mut ptr)).expect("map vb");
            let floats = std::slice::from_raw_parts_mut(ptr.cast::<f32>(), 192 * 3);
            for t in 0..64usize {
                let b = t * 9;
                let x = (t % 8) as f32;
                let y = (t / 8) as f32;
                floats[b..b + 9].copy_from_slice(&[x, y, 0.0, x + 0.5, y, 0.0, x, y + 0.5, 0.0]);
            }
            vb.Unmap(0, None);
            let vb_gpu = vb.GetGPUVirtualAddress();

            let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: 192,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: vb_gpu,
                            StrideInBytes: 12,
                        },
                    },
                },
            };

            // Query prebuild sizes with ALLOW_UPDATE | ALLOW_COMPACTION (exact rt.rs path)
            let geoms_init = [geom, geom, geom, geom];
            let init_flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
            let blas_inputs_init = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: init_flags,
                NumDescs: geoms_init.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geoms_init.as_ptr() },
            };
            let mut blas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            device5.GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs_init, &mut blas_info);
            let blas_stride = blas_info.ResultDataMaxSizeInBytes.next_multiple_of(256);
            let scratch_stride = blas_info
                .ScratchDataSizeInBytes
                .max(blas_info.UpdateScratchDataSizeInBytes)
                .next_multiple_of(256);

            const N_BLAS: usize = 32;
            let blas_buf = mk_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                blas_stride * N_BLAS as u64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            );
            let blas_copy_buf = mk_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                blas_stride * N_BLAS as u64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            );
            let tlas_inputs_probe = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
                    | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE,
                NumDescs: N_BLAS as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
            };
            let mut tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            device5.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs_probe, &mut tlas_info);
            let tlas_buf = mk_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                tlas_info.ResultDataMaxSizeInBytes.next_multiple_of(256),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            );
            let scratch_total = (scratch_stride * N_BLAS as u64)
                .max(tlas_info.ScratchDataSizeInBytes.next_multiple_of(256))
                + 65536;
            let scratch_buf = mk_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                scratch_total,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let post_buf = mk_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                (N_BLAS * 8).max(256) as u64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let inst_buf = mk_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                (N_BLAS * 64) as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let mut iptr = std::ptr::null_mut();
            inst_buf.Map(0, None, Some(&mut iptr)).expect("map inst");
            let inst_slice = std::slice::from_raw_parts_mut(iptr.cast::<D3D12_RAYTRACING_INSTANCE_DESC>(), N_BLAS);
            let blas_base = blas_buf.GetGPUVirtualAddress();
            for (i, d) in inst_slice.iter_mut().enumerate() {
                *d = D3D12_RAYTRACING_INSTANCE_DESC {
                    Transform: [1.0, 0.0, 0.0, i as f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    _bitfield1: (0xFF << 24) | (i as u32),
                    _bitfield2: 0,
                    AccelerationStructure: blas_base + i as u64 * blas_stride,
                };
            }
            inst_buf.Unmap(0, None);

            // Copy & residency staging resources
            let src_up = mk_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                1 << 20,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let dst_def = mk_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                1 << 20,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            );

            let gfx_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gfx_fence");
            let cmp_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("cmp_fence");
            let cpy_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("cpy_fence");
            let res_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("res_fence");
            let ev = CreateEventW(None, false, false, None).expect("event");

            let mut allocs = Vec::new();
            let mut lists = Vec::new();
            let mut cpy_allocs = Vec::new();
            let mut cpy_lists = Vec::new();
            let mut cmp_allocs = Vec::new();
            let mut cmp_lists = Vec::new();
            for _ in 0..4 {
                let a: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let l: ID3D12GraphicsCommandList4 = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None).unwrap();
                l.Close().unwrap();
                allocs.push(a);
                lists.push(l);

                let ca: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).unwrap();
                let cl: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &ca, None).unwrap();
                cl.Close().unwrap();
                cpy_allocs.push(ca);
                cpy_lists.push(cl);

                let ma: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
                let ml: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ma, None).unwrap();
                ml.Close().unwrap();
                cmp_allocs.push(ma);
                cmp_lists.push(ml);
            }

            let t0 = Instant::now();
            let mut gv = 0u64;
            let mut cv = 0u64;
            let mut mv = 0u64;
            let mut rv = 0u64;
            let strip_on_update = std::env::var("REPRO_STRIP_COMPACTION").ok().as_deref() != Some("0");

            for frame in 0u64..400 {
                let slot = (frame % 4) as usize;
                if frame >= 4 {
                    let wait_v = frame - 3;
                    if gfx_fence.GetCompletedValue() < wait_v {
                        gfx_fence.SetEventOnCompletion(wait_v, ev).unwrap();
                        let w = WaitForSingleObject(ev, 10_000);
                        assert_eq!(w, windows::Win32::Foundation::WAIT_OBJECT_0, "HANG at frame {frame}, removed={:?}", device.GetDeviceRemovedReason());
                    }
                }

                // 1) Async residency enqueue + queue wait (like residency.rs)
                if frame % 4 == 0 {
                    let mut tex: Option<ID3D12Resource> = None;
                    device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                            D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT,
                            &D3D12_RESOURCE_DESC {
                                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                                Width: 256,
                                Height: 256,
                                DepthOrArraySize: 1,
                                MipLevels: 1,
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                                Flags: D3D12_RESOURCE_FLAG_NONE,
                                ..Default::default()
                            },
                            D3D12_RESOURCE_STATE_COMMON,
                            None,
                            &mut tex,
                        )
                        .expect("not-resident tex");
                    let tex = tex.unwrap();
                    let p: ID3D12Pageable = tex.cast().unwrap();
                    rv += 1;
                    device3.EnqueueMakeResident(D3D12_RESIDENCY_FLAG_NONE, &[Some(p)], &res_fence, rv).expect("EnqueueMakeResident");
                    gfx_q.Wait(&res_fence, rv).expect("gfx wait res");
                    cpy_q.Wait(&res_fence, rv).expect("cpy wait res");
                }

                // 2) Copy queue upload + signal -> Graphics waits on copy
                cpy_allocs[slot].Reset().unwrap();
                cpy_lists[slot].Reset(&cpy_allocs[slot], None).unwrap();
                cpy_lists[slot].CopyBufferRegion(&dst_def, 0, &src_up, 0, 65536);
                cpy_lists[slot].Close().unwrap();
                cpy_q.ExecuteCommandLists(&[Some(cpy_lists[slot].cast().unwrap())]);
                cv += 1;
                cpy_q.Signal(&cpy_fence, cv).unwrap();

                // 3) Compute queue waits on previous graphics, signals cmp_fence
                if gv > 0 {
                    cmp_q.Wait(&gfx_fence, gv).unwrap();
                }
                cmp_allocs[slot].Reset().unwrap();
                cmp_lists[slot].Reset(&cmp_allocs[slot], None).unwrap();
                cmp_lists[slot].Close().unwrap();
                cmp_q.ExecuteCommandLists(&[Some(cmp_lists[slot].cast().unwrap())]);
                mv += 1;
                cmp_q.Signal(&cmp_fence, mv).unwrap();

                // 4) Graphics waits on copy + compute, then runs RTAS builds/updates/copies
                //    modeled on GTA VI list 6: compute pass + postbuild queries + BuildBatch
                //    + VUID-03667 flag mismatch + TLAS + CLONE + COPY dispatch.
                gfx_q.Wait(&cpy_fence, cv).unwrap();
                gfx_q.Wait(&cmp_fence, mv).unwrap();

                allocs[slot].Reset().unwrap();
                lists[slot].Reset(&allocs[slot], None).unwrap();
                let l4 = &lists[slot];
                let updating = frame > 0 && frame % 20 != 0;
                let flags = if updating {
                    if strip_on_update {
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                            | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE
                    } else {
                        init_flags | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE
                    }
                } else {
                    init_flags
                };
                // Multi-geometry BLAS (4 geometries per BLAS, like skinned cutscene meshes)
                let geoms = [geom, geom, geom, geom];
                let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                    Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                    Flags: flags,
                    NumDescs: geoms.len() as u32,
                    DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geoms.as_ptr() },
                };
                // Transition vertex/instance buffer UAV -> NON_PIXEL_SR (no uav_barrier, mirroring INSTANCES -> TLAS)
                let post_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                    DestBuffer: post_buf.GetGPUVirtualAddress(),
                    InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
                };
                for i in 0..N_BLAS {
                    let dst = blas_base + i as u64 * blas_stride;
                    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: dst,
                        Inputs: blas_inputs,
                        SourceAccelerationStructureData: if updating { dst } else { 0 },
                        ScratchAccelerationStructureData: scratch_buf.GetGPUVirtualAddress() + i as u64 * scratch_stride,
                    };
                    // Mix postbuild queries on non-updating builds inside same BuildBatch
                    let post = (!updating && i % 2 == 0).then(|| D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                        DestBuffer: post_desc.DestBuffer + (i as u64) * 8,
                        InfoType: post_desc.InfoType,
                    });
                    l4.BuildRaytracingAccelerationStructure(&desc, post.as_ref().map(std::slice::from_ref));
                }
                // Scoped UAV barrier (like rt.rs build_barriers)
                l4.ResourceBarrier(&[resource_uav_barrier(&blas_buf), resource_uav_barrier(&scratch_buf)]);
                // TLAS build / update
                let tlas_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: tlas_buf.GetGPUVirtualAddress(),
                    Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
                            | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                            | if updating {
                                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE
                            } else {
                                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE
                            },
                        NumDescs: N_BLAS as u32,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                            InstanceDescs: inst_buf.GetGPUVirtualAddress(),
                        },
                    },
                    SourceAccelerationStructureData: if updating { tlas_buf.GetGPUVirtualAddress() } else { 0 },
                    ScratchAccelerationStructureData: scratch_buf.GetGPUVirtualAddress(),
                };
                l4.BuildRaytracingAccelerationStructure(&tlas_desc, None);
                l4.ResourceBarrier(&[uav_barrier()]);
                if frame % 10 == 5 {
                    l4.CopyRaytracingAccelerationStructure(
                        blas_copy_buf.GetGPUVirtualAddress(),
                        blas_base,
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE,
                    );
                    l4.ResourceBarrier(&[resource_uav_barrier(&blas_copy_buf)]);
                }
                l4.Close().unwrap();
                gfx_q.ExecuteCommandLists(&[Some(l4.cast().unwrap())]);
                gv += 1;
                gfx_q.Signal(&gfx_fence, gv).unwrap();
            }
            if gfx_fence.GetCompletedValue() < gv {
                gfx_fence.SetEventOnCompletion(gv, ev).unwrap();
                let w = WaitForSingleObject(ev, 10_000);
                assert_eq!(w, windows::Win32::Foundation::WAIT_OBJECT_0, "FINAL HANG, removed={:?}", device.GetDeviceRemovedReason());
            }
            eprintln!("REPRO_OK: 400 frames RTAS+3-queue+residency completed in {:.2}s (strip_on_update={strip_on_update})", t0.elapsed().as_secs_f64());
        }
    }
}

#[cfg(test)]
mod cpu_overhaul_tests {
    use super::{
        AcceptedBuild, COPY_ACCESS, DestBatch, HEAP_SLOTS, ListAccess, LiveCache, PostCopyBarriers, PublishedInto,
        Recordings, SLOTS_EPOCH, Shown, SlotNow, Structure, Titles, Versions, heap_slots_mut, map, map_read,
        publish_builds, readers_into, slot_owners, slots_snapshot, still_previous,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;

    /// Every change of the heap slots moves the epoch a snapshot is read at,
    /// so `heap_structures` reads the slots again after its cold path only
    /// when something changed them.
    #[test]
    fn slot_changes_invalidate_the_snapshot_epoch() {
        let (_, before) = slots_snapshot();
        drop(heap_slots_mut());
        let (_, after) = slots_snapshot();
        assert!(after > before, "a change bumps the epoch");
        let _held = HEAP_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        assert!(SLOTS_EPOCH.load(Ordering::Relaxed) >= after);
    }

    #[test]
    fn titles_deduplicate_inline_and_past_the_inline_window() {
        let mut t = Titles::default();
        for i in 0..40u64 {
            assert!(t.insert(i * 0x100));
        }
        for i in 0..40u64 {
            assert!(!t.insert(i * 0x100), "a repeat of {i}");
        }
        let mut all: Vec<_> = t.iter().collect();
        all.sort_unstable();
        assert_eq!(all, (0..40u64).map(|i| i * 0x100).collect::<Vec<_>>());
    }

    /// The batched readers keep the newest, every other outstanding
    /// generation and the published one, each once.
    #[test]
    fn readers_into_appends_outstanding_and_published_once() {
        let mut v: Versions<u32> = Versions::new();
        let a = v.record_on(1u32, false, 1);
        assert!(v.submit(&a, false).is_some());
        let b = v.record_on(2u32, false, 2);
        let mut held: smallvec::SmallVec<[Arc<super::Generation<u32>>; 8]> = smallvec::SmallVec::new();
        readers_into(&v, Some(&a), &mut held);
        assert_eq!(held.len(), 2);
        assert!(Arc::ptr_eq(&held[0], &b));
        assert!(Arc::ptr_eq(&held[1], &a));
        // A second title appends without deduplicating against the first.
        let mut w: Versions<u32> = Versions::new();
        let c = w.record_on(3u32, false, 1);
        let published = Arc::new(super::Generation { allocation: 0, build: 0, list: 0, data: 9u32 });
        readers_into(&w, Some(&published), &mut held);
        assert_eq!(held.len(), 4);
        assert!(Arc::ptr_eq(&held[2], &c));
        assert!(Arc::ptr_eq(&held[3], &published));
    }

    /// Two lists recording top levels at one map state keep their own
    /// scoped tables; a shared one serves every list; a newer state lets
    /// go of all older ones.
    #[test]
    fn live_cache_keeps_scoped_tables_per_list() {
        let mut c = LiveCache::<u32>::new();
        assert!(c.put(5, Some(1), Arc::new(10)).is_empty());
        assert!(c.put(5, Some(2), Arc::new(20)).is_empty());
        assert_eq!(c.get(5, 1).as_deref(), Some(&10));
        assert_eq!(c.get(5, 2).as_deref(), Some(&20));
        assert!(c.get(5, 3).is_none());
        assert!(c.get(6, 1).is_none(), "a newer map state misses");
        // The same list again replaces only its own entry.
        assert_eq!(c.put(5, Some(1), Arc::new(11)).len(), 1);
        assert_eq!(c.get(5, 2).as_deref(), Some(&20));
        // More lists than entries: the oldest go round-robin, others stay.
        for list in 3..=5 {
            c.put(5, Some(list), Arc::new(list as u32 * 10));
        }
        assert_eq!(c.scoped.iter().flatten().count(), super::LIVE_SCOPED);
        // A newer state: everything older is let go of.
        let old = c.put(6, None, Arc::new(60));
        assert_eq!(old.len(), super::LIVE_SCOPED);
        assert_eq!(c.get(6, 42).as_deref(), Some(&60));
        // A table made from an older map than one kept is not kept.
        let stale = Arc::new(1);
        assert!(c.put(5, Some(1), stale).is_empty());
        assert!(c.get(5, 1).is_none());
        assert_eq!(c.get(6, 1).as_deref(), Some(&60));
    }

    /// A record of a structure in `resource` at `gpu`, for [`MAP`](super::MAP).
    fn structure(resource: &ID3D12Resource, gpu: u64, top: bool) -> Structure {
        Structure {
            resource: resource.clone(),
            gpu,
            size: 256,
            lease: None,
            span: None,
            top,
            updatable: false,
            build_flags: 0,
            geom_sig: 0,
            holds: None,
            range: None,
            ranges: None,
            compactable: false,
            compacted: None,
            refitted: false,
            updated: None,
        }
    }

    /// A full bottom-level build of job `k` into `dest`, sized against build `previous`.
    fn accepted(k: usize, dest: u64, previous: Option<u64>, resource: &ID3D12Resource) -> AcceptedBuild<'static> {
        AcceptedBuild {
            k,
            dest,
            previous,
            title_scratch: None,
            need: 256,
            post: None,
            keep_whole: false,
            updating: false,
            counter: super::C_BUILDS,
            desc: Default::default(),
            structure: structure(resource, dest, false),
        }
    }

    /// A mixed batch through the real `publish_builds`: a destination another
    /// list replaced (and submitted) after the batch was sized is rejected and
    /// gives back exactly its one claim, so a later cross-list copy from the
    /// replacement is pinned; a destination claimed twice, its first build
    /// overtaken and its repeat accepted, keeps the repeat's claim; and an
    /// untouched destination is published with its claim.
    #[test]
    fn rejected_build_gives_back_its_claim_for_a_later_cross_list_copy() {
        let Some(device) = warp_device() else {
            eprintln!("no WARP device: publication claim check skipped");
            return;
        };
        let resource = warp_buffer(&device).expect("a WARP buffer");
        // Unique addresses and lists: MAP and COPY_ACCESS are process-wide.
        let (overtaken, twice, fresh) = (0x7A5E_0000_1000u64, 0x7A5E_0000_2000, 0x7A5E_0000_3000);
        let (ours, other, copier) = (0x7A5E_0001u64, 0x7A5E_0002, 0x7A5E_0003);
        let submit_on = |at: u64, gpu: u64, replacement: bool| {
            let mut guard = map();
            let v = guard.get_or_insert_with(BTreeMap::new).entry(at).or_insert_with(Versions::new);
            let g = v.record_on(structure(&resource, gpu, false), replacement, other);
            v.submit(&g, false).unwrap();
            g.build
        };
        // The builds standing when the batch is sized, by another list.
        let standing = [overtaken, twice].map(|at| submit_on(at, at, false));
        // The batch claims every destination before its preparation.
        let mut access = ListAccess::new(ours);
        {
            let mut active = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
            for at in [overtaken, twice, twice, fresh] {
                assert!(access.write(&mut active, at));
            }
        }
        // The other list replaces both (submitted) before the batch publishes.
        let replaced = [overtaken, twice].map(|at| submit_on(at, at + 0x100, true));
        let mut batch = vec![
            accepted(0, overtaken, Some(standing[0]), &resource),
            accepted(1, twice, Some(standing[1]), &resource),
            // The repeat is read again (`DestBatch`): sized against the replacement.
            accepted(2, twice, Some(replaced[1]), &resource),
            accepted(3, fresh, None, &resource),
        ];
        let (mut writes, mut scratch_len, mut build_memory, mut build_resources) = (Vec::new(), 0u64, Vec::new(), Vec::new());
        let (mut slots, mut recording, mut descs) = (0u32, Recordings::default(), Vec::new());
        #[cfg(feature = "diagnostics")]
        let mut published = Vec::new();
        let mut into = PublishedInto {
            list: ours,
            writes: &mut writes,
            scratch_len: &mut scratch_len,
            build_memory: &mut build_memory,
            build_resources: &mut build_resources,
            slots: &mut slots,
            recording: &mut recording,
            descs: &mut descs,
            #[cfg(feature = "diagnostics")]
            published: &mut published,
        };
        publish_builds(&mut batch, &mut into, &mut access);
        assert!(batch.is_empty());
        assert_eq!(descs.iter().map(|d| d.1).collect::<Vec<_>>(), [2, 3], "only the current builds publish");
        assert_eq!(build_memory.len(), 2);
        {
            let active = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!active.contains_key(&overtaken), "the overtaken build's claim went back");
            assert_eq!(active[&twice].writers.as_slice(), [ours], "the accepted repeat keeps its one claim");
            assert_eq!(active[&fresh].writers.as_slice(), [ours]);
        }
        let mut claimed = access.writes.clone();
        claimed.sort_unstable();
        assert_eq!(claimed, [twice, fresh]);
        {
            // MAP, then COPY_ACCESS (each copy's claims go back as it drops).
            let guard = map_read();
            let m = guard.as_ref().unwrap();
            assert_eq!(m[&overtaken].build, replaced[0], "the newer writer stands");
            // The replacement's copy is pinned: no claim of ours is left on it.
            let mut copy = ListAccess::new(copier);
            assert!(copy.copy(overtaken, &m[&overtaken], 0x7A5E_0000_9000));
            assert_eq!(copy.read, Some(overtaken));
            // Ours stays the newest writer of `twice`: a foreign copy is refused.
            let mut refused = ListAccess::new(copier);
            assert!(!refused.copy(twice, &m[&twice], 0x7A5E_0000_A000));
        }
        // The unsubmitted recording rolls back our builds; then the rest goes.
        drop(recording);
        drop(access);
        let gone: Vec<_> = {
            let mut guard = map();
            let m = guard.as_mut().unwrap();
            assert!(!m.contains_key(&fresh));
            [overtaken, twice].map(|at| m.remove(&at)).into_iter().collect()
        };
        drop(gone);
        let active = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        for at in [overtaken, twice, fresh, 0x7A5E_0000_9000, 0x7A5E_0000_A000] {
            assert!(!active.contains_key(&at), "claims of {at:#x} left");
        }
    }

    /// The final locked pass checks the epoch on every path: a concurrent
    /// `show()` that retargets a slot after the dispatch's snapshot (on the
    /// fast path, no slot stale or unmade) is read again under the lock, so
    /// the dispatch keeps the new title's structure and its readers, and the
    /// earlier read is handed back to be dropped with no lock held.
    #[test]
    fn final_pass_reads_slots_again_after_a_concurrent_show() {
        let Some(device) = warp_device() else {
            eprintln!("no WARP device: slot epoch check skipped");
            return;
        };
        let resource = warp_buffer(&device).expect("a WARP buffer");
        let handle = 0x7A5E_5107_0000u64;
        let (old_title, new_title) = (0x7A5E_0000_B000u64, 0x7A5E_0000_C000);
        let make = |title: u64| {
            let mut guard = map();
            let v = guard.get_or_insert_with(BTreeMap::new).entry(title).or_insert_with(Versions::new);
            let g = v.record_on(structure(&resource, title, true), false, 0x7A5E_0004);
            v.submit(&g, false).unwrap();
            g
        };
        let (old, new) = (make(old_title), make(new_title));
        let shown = |g: &Arc<super::Generation>| Shown { resource: resource.clone(), gpu: g.gpu, generation: Some(g.clone()) };
        heap_slots_mut().get_or_insert_with(Default::default).by_handle.insert(handle, (old_title, Some(shown(&old))));
        // The dispatch's snapshot: the slot shows the old title.
        let (mut slots, epoch) = slots_snapshot();
        assert!(slots.iter().any(|s| s.handle == handle && s.title == old_title));
        // A concurrent show() retargets the slot before the final pass.
        heap_slots_mut().get_or_insert_with(Default::default).by_handle.insert(handle, (new_title, Some(shown(&new))));
        let mut held = smallvec::SmallVec::new();
        let retired = slot_owners(&mut slots, epoch, &mut held);
        assert!(retired.iter().any(|s| s.handle == handle && s.title == old_title), "the earlier read is handed back");
        let slot = slots.iter().find(|s| s.handle == handle).unwrap();
        assert_eq!(slot.title, new_title);
        assert!(matches!(&slot.now, Some(SlotNow::Generation(g)) if Arc::ptr_eq(g, &new)));
        assert!(held.iter().any(|g| Arc::ptr_eq(g, &new)), "the new title's readers are kept");
        assert!(!held.iter().any(|g| Arc::ptr_eq(g, &old)), "the old title's are not");
        drop(retired);
        // Read at the current epoch, the pass keeps what it was given (other
        // tests may move the epoch meanwhile: the outcome is checked, not the path).
        let (mut again, at) = slots_snapshot();
        held.clear();
        drop(slot_owners(&mut again, at, &mut held));
        assert!(again.iter().any(|s| s.handle == handle && s.title == new_title));
        assert!(held.iter().any(|g| Arc::ptr_eq(g, &new)));
        drop((slots, again, held));
        let slot = heap_slots_mut().as_mut().and_then(|s| s.by_handle.remove(&handle));
        drop(slot);
        let gone: Vec<_> = {
            let mut guard = map();
            let m = guard.as_mut().unwrap();
            [old_title, new_title].map(|t| m.remove(&t)).into_iter().collect()
        };
        drop(gone);
    }

    #[test]
    fn destination_repeats_are_flagged() {
        let mut m: BTreeMap<u64, Versions<u32>> = BTreeMap::new();
        let a = m.entry(0x100).or_insert_with(Versions::new).record_on(1, false, 1);
        assert!(still_previous(&m, 0x100, Some(a.build)));
        assert!(still_previous(&m, 0x200, None));
        m.entry(0x200).or_insert_with(Versions::new).record_on(2, false, 2);
        assert!(!still_previous(&m, 0x200, None), "a newer writer stands");
        let mut dests = DestBatch::default();
        assert!(!dests.repeat(0x100));
        assert!(!dests.repeat(0x200));
        assert!(dests.repeat(0x100));
    }

    /// Asserts `barriers` are scoped UAV barriers on `expected`, in order.
    fn assert_scoped(barriers: &[D3D12_RESOURCE_BARRIER], expected: &[&ID3D12Resource]) {
        assert_eq!(barriers.len(), expected.len());
        for (b, r) in barriers.iter().zip(expected) {
            assert_eq!(b.Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
            // SAFETY: UAV barriers just built.
            let on = unsafe { b.Anonymous.UAV.pResource.as_ref().map(Interface::as_raw) };
            assert_eq!(on, Some(r.as_raw()), "a barrier on each buffer copied into, never a global one");
        }
    }

    /// No copy: no barrier (never a global one). Two buffers, one copied
    /// into twice: one scoped barrier each. Ten buffers (past the eight
    /// inline, so the set spills to the heap), each copied into twice: ten
    /// barriers, in first-copied order.
    #[test]
    fn post_copy_barriers_are_scoped_and_deduplicated() {
        assert!(PostCopyBarriers::default().barriers().is_empty());
        let Some(device) = warp_device() else {
            eprintln!("no WARP device: scoped barrier check skipped");
            return;
        };
        let buffers: Vec<ID3D12Resource> = (0..10).map(|_| warp_buffer(&device).expect("a WARP buffer")).collect();
        let mut two = PostCopyBarriers::default();
        two.push(&buffers[0]);
        two.push(&buffers[1]);
        two.push(&buffers[0]);
        assert!(!two.buffers.spilled());
        assert_scoped(&two.barriers(), &[&buffers[0], &buffers[1]]);
        let mut many = PostCopyBarriers::default();
        for b in buffers.iter().chain(buffers.iter().rev()) {
            many.push(b);
        }
        assert!(many.buffers.spilled(), "more than the inline eight");
        assert_eq!(many.buffers.len(), buffers.len());
        assert_scoped(&many.barriers(), &buffers.iter().collect::<Vec<_>>());
    }

    /// A standalone WARP device (none: no WARP here).
    fn warp_device() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: a standalone WARP device.
        unsafe {
            let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
            device
        }
    }

    /// A small committed UAV buffer on `device`.
    fn warp_buffer(device: &ID3D12Device) -> Option<ID3D12Resource> {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: a committed buffer on a live device.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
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
                    &mut r,
                )
                .ok()?;
        }
        r
    }
}
