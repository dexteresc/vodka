//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! Root views of the engine's size are taken exactly that far, whole
//! (`crate::rootsize`, `Shadow::take_exact`).
//! The rules about ranges shaders write are the same there.
//!
//! The copy-back of what shaders wrote runs on a thread of its own (the
//! relay), beside the submitting thread and outside the submission lock;
//! `crate::host::late` says what it does (it is off in the timing run;
//! what follows is not). So a copy keeps:
//!
//! - the ranges shaders may be writing are counted per submission
//!   ([`Flights`]): a range two flights declared stays closed to refreshes
//!   until both have been copied back;
//! - the merge of what the card wrote never stores into memory the card
//!   may be writing ([`merge_piece`]): what it learns goes into title
//!   memory and into the copy's reference (the snapshot, or the CPU's side
//!   of a copy in the card's memory), under that reference's lock. Into
//!   title memory it stores only the bytes the card changed: the title's
//!   threads may be writing the bytes between them ([`store_runs`]);
//! - what goes up to a copy in the card's memory is numbered
//!   ([`card_dirty`]), so that a merge can tell the title's bytes the card
//!   had not received from bytes the card wrote.
//!
//! The table of title buffers' lock, and the lock of the uploads waiting
//! ([`first_sends`]), protect what they hold; a host call that makes memory
//! is made with no such lock held, since the frame's threads wait for
//! them, and its result is stored under the lock with the entry looked up
//! again ([`lookup`], [`owned_upload`], `crate::staging`).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Heap, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::host::{HostList, host};

/// `LARP_OBJECT_DIRECT=1` (opt-in, default off): buffer objects written in place.
mod objdirect;

/// `LARP_OBJECT_DIRECT`'s line with the frame line, when in use.
pub(crate) fn object_direct_line(frames: f64) {
    objdirect::line(frames);
}

/// Diagnostics, `LARP_OBJECT_DIRECT`: at a submission, the next copies
/// written in place re-checked (never read back over PCIe).
#[cfg(feature = "diagnostics")]
pub(crate) fn object_check_sweep() {
    objdirect::check::sweep();
}
pub(crate) mod cold_skip;

use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    /// `buffer`'s bytes and creation flags, asked of the host once
    /// ([`Shadow::host_shape`]).
    host_shape: std::sync::OnceLock<(u64, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS)>,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Per 2 MiB chunk (`cold_skip::CHUNK_PAGES`) from `start`: last journal
    /// mark seen when a walk left every page fresh.
    verified: Mutex<Vec<u64>>,
    /// Clean spans `(from, to) -> (guarded, asked_at, region_epoch)` for O(1)
    /// skip checks without scanning `copied`.
    clean_spans: Mutex<std::collections::HashMap<(usize, usize), (bool, u64, u64)>>,
    /// Whether the memory is write-watched: unknown, yes, no, or guarded view.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Pending>,
    /// Lock-free hint: true whenever `pending` may be non-empty.
    has_pending: AtomicBool,
    /// How many submissions not yet copied back declared each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// The frame a title buffer's copy was last asked for in (for the
    /// count of small copies asked for per frame, [`SMALL`]).
    seen: AtomicU64,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// `buffer` is in the card's memory and `data` maps it there
    /// (write-combined, over the bus): the CPU writes it and must not read
    /// it ([`WINDOW_MAPPED_MOST`]).
    mapped: bool,
    /// The memory is the GPU's
    /// ([`Shadow::owned`]). `buffer` is in the card's memory and the only
    /// holder of the bytes; `data` is null and nothing is copied either way.
    owned: bool,
    /// Of such a copy: a buffer of the write-combined heap the GPU owns from
    /// its creation to its release (`crate::wcheap`), not the alias pool.
    taken: bool,
    /// Of such a copy: a buffer of pieces (`crate::pieces`), over the
    /// pieces' addresses of its slots, not a title buffer's.
    pieces: bool,
    /// Of such a copy: the title's graphics heap fed in the card's memory
    /// (`crate::heapfeed`, [`Shadow::fed_copy`]). Shaped as the copy of
    /// memory the GPU owns, but its truth is title memory, whose bytes go
    /// up to it at its making and at each range the title announces
    /// written; what shaders write stays in it.
    fed: bool,
    /// Of the fed heap: the host heap `buffer` is placed over, for buffers
    /// of the same bytes on another element grid ([`Shadow::on_element`]).
    lines: Option<Lines>,
    /// Of such a copy: a buffer object the CPU writes and the GPU only
    /// reads (`crate::bufobj`). Shaped as the copy of memory the GPU owns,
    /// but its truth is title memory, whose bytes go up to it at its first
    /// use and at each close of a write lock on it.
    uploaded: Option<Arc<crate::bufobj::Object>>,
    /// Of such a copy, with `LARP_OBJECT_DIRECT`: in card memory the CPU
    /// maps, written in place at first use and closes ([`objdirect`]); `None` otherwise.
    /// Never read back over PCIe: every snapshot, compare and merge path
    /// only ever takes copies the GPU owns without one (`owned`).
    object_direct: Option<Box<objdirect::Direct>>,
    /// Of a taken buffer's copy: a readback object (`crate::copyback`),
    /// whose ranges the lists declare written are copied back into title
    /// memory behind their submission.
    readback: Option<Arc<crate::copyback::readbacks::Readback>>,
    /// What the copy holds of final ranges (streamed chunks, the
    /// write-combined heap's buffers), and at which generation
    /// (`crate::finals`).
    held: crate::finals::Held,
    /// Its place in a heap shared with other copies (`crate::ownedslab`).
    slab: Option<crate::ownedslab::Placed>,
    pub(crate) place: crate::cardmem::placeline::Mark,
}

/// The host heap a copy's buffer is placed over, whole, and the buffers
/// placed in it from a later 64 KiB line on ([`Shadow::on_element`]): the
/// fed heap's own heap, or a loose window's heap of its own (with spare
/// lines for the aliases, issue #266).
struct Lines {
    heap: windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    /// The heap's bytes: the copy's buffer's.
    bytes: u64,
    /// Where the CPU maps the copy's buffer, when it is in card memory
    /// the CPU maps (`LARP_HEAP_DIRECT`, `crate::heapfeed`); 0 otherwise.
    mapped: usize,
    /// By line: the buffer from that line to the heap's end. Made at the
    /// first view that needs the line and kept while the copy stands.
    made: Mutex<Vec<(u64, ID3D12Resource)>>,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// Lock-free hint: true whenever `dirty` may be non-empty (LarpCity #5646).
    has_dirty: AtomicBool,
    /// The offsets that went from `dirty` to the card's side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<Vec<(usize, usize, u64)>>,
    /// Lock-free hint: true whenever `sent` is non-empty (tracked in [`CARD_ACTIVE_SENT`]).
    has_sent: AtomicBool,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

impl Drop for Card {
    fn drop(&mut self) {
        if *self.has_sent.get_mut() {
            CARD_ACTIVE_SENT.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Small title buffers' copies (under [`CARD_LEAST`]), alive
/// (they stay in the PC's memory). Then per frame line (taken): 1/2 copies
/// asked for (bound, or brought up to date) in the card's memory and in
/// the PC's only.
pub(crate) static SMALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last frame line, why `Shadow::merge_under_writes` asked for
/// a settle: the copy not write-watched, the journal could not say what
/// the title wrote, no snapshot, more changed runs than a submission
/// takes for copies in the card's memory.
pub(crate) static MERGE_SETTLES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The host copies of big title buffers are in the card's own memory
/// (since one run showed it holds: the BVH skinning list went from 50.5 to
/// 4.5 ms on the card).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of one run, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card:
/// the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// A title buffer of [`CARD_LEAST`] bytes or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back_with`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
///
/// The smallest title buffer whose copy goes to the card's memory, in
/// bytes. One run's gameplay has ten title buffers of 16 MiB or more, 494
/// MB, and 1,650 MB of the card's budget free. From 1 MiB up and 1,024 MB
/// in all ([`CARD_MOST`]; it was 16 and 512): the shader writes of the
/// smaller buffers are then found by the card's hashes too, and with that
/// the first room's walls were drawn in every run.
const CARD_LEAST: u64 = 1 << 20;
/// The most bytes of copies in the card's memory (their "before" twins not
/// counted: a copy shaders write takes its size twice).
const CARD_MOST: u64 = 1024 << 20;

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
/// Lock-free fast-path hints for [`card_dirty`] (LarpCity #5646): avoids
/// locking `CARDED` and every card's `dirty`/`sent` mutexes on submissions
/// where no carded copy changed and none holds unmerged sent ranges.
static CARD_ANY_DIRTY: AtomicBool = AtomicBool::new(false);
static CARD_ACTIVE_SENT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Reusable scratch buffer for `crate::watch::writes_into` so refreshes
    /// do not allocate/free a fresh `Vec<(usize, u64)>` on every range check.
    static WATCH_SCRATCH: std::cell::RefCell<Vec<(usize, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: the size is at least [`CARD_LEAST`]
/// and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64, spilled: &mut bool) -> Option<ID3D12Resource> {
    let (least, most) = (CARD_LEAST, CARD_MOST);
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room by the layer's budget
    // (`crate::cardmem::may_place`), and [`CARD_MOST`] at most.
    if !crate::cardmem::may_place(size) {
        *spilled = true;
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        *spilled = true;
        return None;
    }
    let buffer = host.uav_buffer(crate::hostmem::Pool::Copies, size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies are buffers in
/// the card's memory that the CPU maps (a GPU upload heap: write-combined
/// over the large BAR): 4,096 MB.
///
/// Windows hold what draws and dispatches read from the title's own
/// allocator (root views, vertices, indices, views of memory): one run had
/// 1,452 of them alive, 5,976 MB, every one in the PC's memory, so every
/// such read crossed the bus (the walks' page directory, in that memory,
/// cost the walks 71 ms a frame against 12 in the card's). A mapped window
/// is one buffer: the refresh copies title memory into it as before, the
/// stores going over the bus as the card's copies do now ("sent up"), and
/// shaders read it in the card's memory. Nothing is staged, hashed or sent.
///
/// What it needs is that the CPU never reads the copy: the refresh writes
/// it, and the paths that read a copy are those for shader writes (the
/// snapshot before a submission, the compare and copy-back after), which
/// windows do not take (that run: "0.0 MB compared in 0 ranges of windows outside
/// buffers"; counted on the memory line if one does: it works, slowly),
/// and diagnostics.
///
/// A window is mapped while the bytes are under this number and the card
/// has room by the layer's budget, as for title buffers (`card_for`).
const WINDOW_MAPPED_MOST: u64 = 4096 << 20;

/// Mapped windows ([`WINDOW_MAPPED_MOST`]): bytes alive, windows made,
/// windows left in the PC's memory for room, and declarations of shader
/// writes to them (each makes the CPU read the copy over the bus).
pub(crate) static MAPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Bytes the CPU read from copies mapped in the card's memory (`data` of a
/// copy with `mapped`, write-combined over the bus) since the last
/// frame-rate line, by caller: a snapshot of a declared range (0), the
/// compare of the relay's landing and of a waited-for submission (1,
/// `find_all`), unused (2), the relay's merge (3), diagnostics (4:
/// `cpu_side`).
pub(crate) static MAPPED_READ: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Counts `bytes` read by the CPU from a mapped copy, for `caller` of
/// [`MAPPED_READ`].
fn mapped_read(caller: usize, bytes: usize) {
    MAPPED_READ[caller].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// What can lose or spoil bytes shaders wrote between their submission
/// and its landing, counted since the last frame-rate line (each also said
/// in a warning, the first few times):
///
/// 0. a declared range released (no longer closed to refreshes, its
///    snapshot free to be given back or taken again) by a landing flight
///    while another flight still in the air declared it too
///    (`crate::host`'s landing);
/// 1. a range a landing flight would have released twice, once as a range
///    its shaders write and once as a range its card copies write (it is
///    released once);
/// 2. a snapshot given back with parts still noted for
///    [`take_snapshots`] (they would be copied into memory handed to
///    another copy, and the range compared with nothing);
/// 3. unused;
/// 4. a landing's compare or merge of a declared range of a copy in the
///    PC's memory that found no snapshot: what shaders wrote there is not
///    put back;
/// 5. pieces a landing's merge left because title memory was not there
///    (for a copy in the card's memory: its CPU side took the card's bytes
///    and title memory did not);
/// 6. snapshot parts taken by [`take_snapshots`] (for scale);
/// 7. 4 KiB pieces of our writes into title memory
///    (`crate::host::write_mapped`) that failed: a page not there, or one
///    guarded again between its opening and the write
///    (`crate::watch::our_write`).
pub(crate) static RACE: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Counts one of [`RACE`]'s kinds and, the first eight times of each,
/// says it with `what`.
pub(crate) fn race(kind: usize, what: impl FnOnce() -> String) {
    let n = RACE[kind].fetch_add(1, Ordering::Relaxed);
    static SAID: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    if kind != 6 && SAID[kind].fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(kind, count = n + 1, "shader-written bytes at risk: {}", what());
    }
}

/// A buffer of `size` bytes in the card's memory that the CPU maps, for a
/// window, if it is to be there ([`WINDOW_MAPPED_MOST`]).
fn window_mapped_for(size: u64, spilled: &mut bool) -> Option<(ID3D12Resource, *mut u8)> {
    let host = host()?;
    let room = crate::cardmem::may_place(size);
    if !room || MAPPED[0].fetch_add(size, Ordering::Relaxed) + size > WINDOW_MAPPED_MOST {
        if room {
            MAPPED[0].fetch_sub(size, Ordering::Relaxed);
        }
        MAPPED[2].fetch_add(1, Ordering::Relaxed);
        *spilled = size >= CARD_LEAST && crate::cardmem::placeline::enabled() && host.card_mapped_supported();
        return None;
    }
    let made = host.card_mapped_buffer_as(crate::hostmem::Pool::Copies, size, true);
    if made.is_none() {
        MAPPED[0].fetch_sub(size, Ordering::Relaxed);
    } else {
        MAPPED[1].fetch_add(1, Ordering::Relaxed);
    }
    made
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
///
/// Drains one card's `dirty` ranges into `sent`, prunes `sent` entries up to
/// `fetched`, and updates the lock-free `has_dirty` / `has_sent` /
/// `active_sent` hints (LarpCity #5646). Caller must serialize per-card
/// calls (e.g. under `CARDED`).
fn take_card_dirty(
    dirty: &Mutex<Vec<(usize, usize)>>,
    has_dirty: &AtomicBool,
    sent: &Mutex<Vec<(usize, usize, u64)>>,
    has_sent: &AtomicBool,
    active_sent: &AtomicUsize,
    fetched: u64,
    sent_as: u64,
) -> Vec<(usize, usize)> {
    let dirty_hint = has_dirty.load(Ordering::Acquire);
    let sent_hint = has_sent.load(Ordering::Acquire);
    if !dirty_hint && !sent_hint {
        return Vec::new();
    }
    let mut dirty_guard = dirty.lock().unwrap_or_else(|e| e.into_inner());
    has_dirty.store(false, Ordering::Release);
    let ranges = std::mem::take(&mut *dirty_guard);
    let mut sent_guard = sent.lock().unwrap_or_else(|e| e.into_inner());
    sent_guard.retain(|s| s.2 > fetched);
    sent_guard.extend(ranges.iter().map(|&(a, b)| (a, b, sent_as)));
    let now_sent = !sent_guard.is_empty();
    if now_sent != sent_hint {
        has_sent.store(now_sent, Ordering::Release);
        if now_sent {
            active_sent.fetch_add(1, Ordering::AcqRel);
        } else {
            active_sent.fetch_sub(1, Ordering::AcqRel);
        }
    }
    ranges
}

/// Notes `[from, to)` in a card's `dirty` (joined with the last range where
/// they touch), then sets the card's and the global lock-free hints, both
/// under `dirty`'s lock: a sweep that clears `any_dirty` before this store
/// finds it set again at the next one ([`card_sweep_due`], LarpCity #5646).
fn mark_card_dirty(
    dirty: &Mutex<Vec<(usize, usize)>>,
    has_dirty: &AtomicBool,
    any_dirty: &AtomicBool,
    from: usize,
    to: usize,
) {
    let mut dirty = dirty.lock().unwrap_or_else(|e| e.into_inner());
    match dirty.last_mut() {
        Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
        _ => dirty.push((from, to)),
    }
    has_dirty.store(true, Ordering::Release);
    any_dirty.store(true, Ordering::Release);
}

/// Whether a [`card_dirty`] sweep may find anything: a range marked, or
/// sent ranges not yet merged. `any_dirty` is cleared before the sweep: a
/// range marked after this is either taken by the sweep or sets the hint
/// again for the next one.
fn card_sweep_due(any_dirty: &AtomicBool, active_sent: &AtomicUsize) -> bool {
    if !any_dirty.load(Ordering::Acquire) && active_sent.load(Ordering::Acquire) == 0 {
        return false;
    }
    any_dirty.swap(false, Ordering::AcqRel);
    true
}

pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    if !card_sweep_due(&CARD_ANY_DIRTY, &CARD_ACTIVE_SENT) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let ranges = shadow
            .card
            .as_ref()
            .map(|c| {
                take_card_dirty(
                    &c.dirty,
                    &c.has_dirty,
                    &c.sent,
                    &c.has_sent,
                    &CARD_ACTIVE_SENT,
                    fetched,
                    sent_as,
                )
            })
            .unwrap_or_default();
        if !ranges.is_empty() {
            out.push((shadow, joined(ranges)));
        }
        true
    });
    out
}

/// Ranges in order, those that overlap or touch as one.
pub(crate) fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// The number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// How many submissions that are not copied back yet declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
///
/// A map by range (one run: a list searched from the start at each of the
/// 6,900 declarations a frame, with every flight in the air holding its
/// ranges once the settles were gone).
/// A copy's ranges shaders may be writing ([`Shadow::writing`]), in the
/// order declared, with a set of them: whether a range is there already is
/// asked at every declaration (6,900 a frame in that run), and a list of the
/// ranges of every flight in the air was searched from the start each
/// time.
///
/// `closed` holds the ranges declared only by [`Shadow::closing`]: closed
/// to refreshes and with no snapshot (nothing of them is put back).
#[derive(Default)]
struct Pending {
    list: Vec<(usize, usize)>,
    set: std::collections::HashSet<(usize, usize)>,
    closed: std::collections::HashSet<(usize, usize)>,
}

impl Pending {
    fn contains(&self, range: &(usize, usize)) -> bool {
        self.set.contains(range)
    }

    fn push(&mut self, range: (usize, usize)) {
        if self.set.insert(range) {
            self.list.push(range);
        }
    }

    fn retain(&mut self, mut keep: impl FnMut(&(usize, usize)) -> bool) {
        let (set, closed) = (&mut self.set, &mut self.closed);
        self.list.retain(|r| {
            let kept = keep(r);
            if !kept {
                set.remove(r);
                closed.remove(r);
            }
            kept
        });
    }

    /// Whether `range` is declared only as closed ([`Shadow::closing`]).
    fn closed(&self, range: &(usize, usize)) -> bool {
        !self.closed.is_empty() && self.closed.contains(range)
    }
}

impl std::ops::Deref for Pending {
    type Target = [(usize, usize)];
    fn deref(&self) -> &[(usize, usize)] {
        &self.list
    }
}

#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, 0));
        if f.0 == 0 || f.1 != number {
            f.0 += 1;
            f.1 = number;
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) => {
                    f.0 = f.0.saturating_sub(1);
                    if f.0 == 0 {
                        self.0.remove(range);
                        free.push(*range);
                    }
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free
    }
}

/// The merge of what the card wrote in a stretch of a copy. `now` is what
/// the card's memory holds there, read once; `was` is the copy's reference
/// for the stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `was`) goes into `title`; every other byte of
/// `title` keeps what was read, so a byte the title wrote and the card did
/// not keeps the title's value. The runs of changed bytes that title memory
/// did not already hold are added to `runs`, as (offset in the stretch plus
/// `at`, bytes): those, and only those, are stored into title memory
/// ([`store_runs`]). A byte between them is not stored, not even with the
/// value just read: a title thread may write it between the read and the
/// store, and nothing excludes it (title writes to write-watched memory
/// fault nowhere), so the store would undo the title's write.
///
/// Nothing is stored into `now`'s source here, and the relay's callers
/// store nothing there: the card may be writing it for a later flight at
/// this moment, and a store there, even of the value just read, could undo
/// that write. Each caller sets the reference itself. (The merge of a
/// waited-for submission stores the merged stretch back into the copy.)
fn merge_piece(now: &[u8], was: &[u8], title: &mut [u8], at: usize, runs: &mut Vec<(usize, usize)>) {
    for (a, n) in changed_runs(now, was) {
        let (card, title) = (&now[a..a + n], &mut title[a..a + n]);
        if title != card {
            title.copy_from_slice(card);
            runs.push((at + a, n));
        }
    }
}

/// Stores the runs of a merge ([`merge_piece`]) into title memory: `runs`
/// are (offset, bytes) in `bytes`, whose offset 0 is title address `start`,
/// in order. One [`crate::watch::our_write`] over the runs' cover, from the
/// first run's first byte to the last run's last: the notices of a layer
/// write (final ranges, buffer objects, the title's textures, the fed heap)
/// and the opening of the guarded blocks are made once for the cover, under
/// one hold of the guards' lock, and the runs are written one by one
/// inside it. The notices over the cover are more than was stored, never
/// less: each only makes its consumer take title memory again. The bytes
/// between runs are not written, so the kernel's write watch marks only
/// the pages of runs; a title write between them marks its own.
///
/// What it costs: one kernel write (`crate::host::write_mapped`) per run,
/// all of them inside the one hold of the guards' lock, which a title
/// write to a guarded block anywhere waits for. A stretch of values the
/// card changed in some bytes and not others (floats whose high byte
/// stays) is a run every few bytes ([`STORED`] counts them). The bytes
/// stored; the runs not wholly stored (title memory not writable there,
/// `crate::host::write_mapped`) are added to `failed`, in order.
fn store_runs(start: usize, bytes: &[u8], runs: &[(usize, usize)], failed: &mut Vec<(usize, usize)>) -> usize {
    let (Some(&(first, _)), Some(&(last, n))) = (runs.first(), runs.last()) else {
        return 0;
    };
    let mut stored = 0;
    crate::watch::our_write(start + first, last + n - first, || {
        for &(a, n) in runs {
            if crate::host::write_mapped((start + a) as *mut u8, bytes[a..a + n].as_ptr(), n) {
                stored += n;
            } else {
                failed.push((a, n));
            }
        }
    });
    #[cfg(feature = "diagnostics")]
    for (count, v) in STORED.iter().zip([1, runs.len(), last + n - first, stored]) {
        count.fetch_add(v as u64, Ordering::Relaxed);
    }
    stored
}

/// A relay's reference (`held`, the stretch of the copy's reference that
/// starts at offset `from` of the merged stretch) takes what the card wrote
/// (`now`), except where a run of the merge could not be stored (`failed`,
/// offsets in the merged stretch, in order): there it keeps what it held,
/// so the card's bytes still differ from it and the next merge stores them
/// again (larp #5122).
fn take_stored(held: &mut [u8], now: &[u8], from: usize, failed: &[(usize, usize)]) {
    let end = from + held.len();
    let mut at = from;
    for &(a, n) in failed {
        let (a, b) = (a.max(from), (a + n).min(end));
        if a >= b {
            continue;
        }
        if at < a {
            held[at - from..a - from].copy_from_slice(&now[at - from..a - from]);
        }
        at = at.max(b);
    }
    if at < end {
        held[at - from..].copy_from_slice(&now[at - from..]);
    }
}

/// Diagnostics, since the last frame-rate line, of [`store_runs`]: stores,
/// their runs, the bytes from each store's first run to its last, and the
/// bytes stored ([`back_line`] says them).
#[cfg(feature = "diagnostics")]
static STORED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `[from, to)` without the ranges of `skip`, in order.
pub(crate) fn outside(from: usize, to: usize, skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    outside_ranges(&[(from, to)], skip)
}

// Tequila v0.2.0 (#641). `cut` returns disjoint requests in address order,
// so a pending write need only be sorted once and retired at its right edge.
fn outside_ranges(ranges: &[(usize, usize)], mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut pending = skip.as_slice();
    let mut out = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges {
        let mut at = from;
        while let Some(&(a, b)) = pending.first() {
            if a >= to {
                break;
            }
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
            if b > to {
                // The same write may also cover the next request.
                break;
            }
            pending = &pending[1..];
        }
        if at < to {
            out.push((at, to));
        }
    }
    out
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in one run).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// Maximum total capacity (64 MiB) and single-buffer ceiling retained in [`POOL`].
const SNAPSHOT_POOL_KEPT: usize = 64 << 20;

/// Returns a snapshot buffer to the pool: refuses zero-capacity buffers and
/// single buffers larger than [`SNAPSHOT_POOL_KEPT`], keeps at most 8 buffers
/// totaling at most [`SNAPSHOT_POOL_KEPT`] bytes, and drops evictions outside
/// [`POOL`]'s lock.
fn give_back(v: Vec<u8>) {
    if v.capacity() == 0 || v.capacity() > SNAPSHOT_POOL_KEPT {
        return;
    }
    let dropped = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.push(v);
        pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
        let mut dropped = if pool.len() > 8 {
            pool.drain(8..).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut total = 0usize;
        let mut i = 0;
        while i < pool.len() {
            let next = total.saturating_add(pool[i].capacity());
            if next <= SNAPSHOT_POOL_KEPT {
                total = next;
                i += 1;
            } else {
                dropped.push(pool.remove(i));
            }
        }
        dropped
    };
    drop(dropped);
}

const NOT_WATCHED: u8 = 2;
const WATCHED_GUARDED: u8 = 3;

/// Whether `copy_stale` skips 2 MiB chunks with unchanged journal marks
/// (`LARP_COLD_SKIP=0` disables, `LARP_COLD_SKIP=alt` alternates; on by default).
fn cold_skip() -> bool {
    match cold_skip::mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20)
                .is_multiple_of(2);
            static LAST: AtomicU8 = AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "refreshes pass over chunks with no write since from now (LARP_COLD_SKIP=alt): {}",
                    if on {
                        "ON"
                    } else {
                        "off, every page looked at as usual"
                    }
                );
            }
            on
        }
    }
}

/// With [`cold_skip`], since the last log: pages looked at one by one, pages
/// passed over without walking.
static COLD_SKIP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Logs [`cold_skip`] stats alongside periodic frame metrics when active.
#[cfg(feature = "diagnostics")]
fn cold_skip_log(frames: f64) {
    let [walked, passed] = COLD_SKIP.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    if walked + passed == 0 {
        return;
    }
    let frames = frames.max(1.0);
    tracing::info!(
        "refreshes with LARP_COLD_SKIP per frame: {:.0} pages of 64 KiB passed over, {:.0} looked at ({:.1}% passed over)",
        passed as f64 / frames,
        walked as f64 / frames,
        passed as f64 * 100.0 / (walked + passed) as f64
    );
}

struct StalePlan {
    runs: Vec<(usize, usize)>,
    #[cfg(feature = "diagnostics")]
    why: Vec<(usize, usize, bool)>,
    walked: usize,
    passed: usize,
}

#[derive(Clone, Copy)]
enum PiecePage {
    Clean,
    Whole,
    Sub(u16),
}

fn push_contiguous_run(runs: &mut Vec<(usize, usize)>, a: usize, b: usize) {
    if a >= b {
        return;
    }
    if let Some(last) = runs.last_mut()
        && a <= last.1
    {
        last.1 = last.1.max(b);
    } else {
        runs.push((a, b));
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_stale_spans(
    start: usize,
    len: usize,
    copied: &mut [u64],
    verified: Option<&mut Vec<u64>>,
    from: usize,
    to: usize,
    now: u64,
    written: &[(usize, u64)],
    subs: &[(usize, u64, u64, u16)],
    marks: Option<&[(usize, u64)]>,
) -> StalePlan {
    const KERNEL_PAGE: usize = 4096;
    const SUB_PAGES: usize = PAGE / KERNEL_PAGE;
    let base = start / PAGE;
    let end = start + len;
    let pages = base..base + copied.len();
    let mut chunks = marks
        .zip(verified)
        .map(|(marks, v)| cold_skip::Chunks::new(v, pages, marks));
    let mut writes = written.iter().peekable();
    let mut sub_iter = subs.iter().peekable();
    let (mut runs, mut run): (Vec<(usize, usize)>, Option<usize>) = (Vec::new(), None);
    #[cfg(feature = "diagnostics")]
    let mut why = Vec::new();
    let (mut walked, mut passed) = (0usize, 0usize);
    let last = (to - 1) / PAGE;
    for span in cold_skip::spans(from / PAGE, last) {
        if chunks.as_ref().is_some_and(|c| c.unchanged(&span)) {
            if let Some(first) = run.take() {
                push_contiguous_run(&mut runs, (first * PAGE).max(from), (span.start * PAGE).min(to));
            }
            passed += span.len();
            continue;
        }
        walked += span.len();
        let mut all_fresh = true;
        for page in span.clone() {
            while writes.peek().is_some_and(|w| w.0 < page) {
                writes.next();
            }
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            while sub_iter.peek().is_some_and(|s| s.0 < page) {
                sub_iter.next();
            }
            let sub = sub_iter
                .peek()
                .filter(|s| s.0 == page && s.1 == write && write != 0)
                .map(|s| (s.2, s.3));
            let at = &mut copied[page - base];
            let taken = *at;
            if taken == 0 || write > taken {
                #[cfg(feature = "diagnostics")]
                {
                    let (x, y) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
                    why.push((x, y, taken == 0));
                }
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                all_fresh &= cold_skip::fresh(*at, write);
                if let Some((prev_ask, bits)) = sub
                    && taken != 0
                    && prev_ask <= taken
                    && bits != 0
                    && bits != u16::MAX
                {
                    if let Some(first) = run.take() {
                        push_contiguous_run(&mut runs, (first * PAGE).max(from), (page * PAGE).min(to));
                    }
                    let mut k = 0usize;
                    while k < SUB_PAGES {
                        if bits & (1 << k) == 0 {
                            k += 1;
                            continue;
                        }
                        let k_start = k;
                        while k < SUB_PAGES && (bits & (1 << k)) != 0 {
                            k += 1;
                        }
                        let sub_from = (page * PAGE + k_start * KERNEL_PAGE).max(from);
                        let sub_to = (page * PAGE + k * KERNEL_PAGE).min(to);
                        push_contiguous_run(&mut runs, sub_from, sub_to);
                    }
                } else {
                    run.get_or_insert(page);
                }
            } else {
                all_fresh &= cold_skip::fresh(*at, write);
                if let Some(first) = run.take() {
                    push_contiguous_run(&mut runs, (first * PAGE).max(from), (page * PAGE).min(to));
                }
            }
        }
        if let Some(chunks) = chunks.as_mut() {
            chunks.walked(&span, all_fresh);
        }
    }
    if let Some(first) = run {
        push_contiguous_run(&mut runs, (first * PAGE).max(from), ((last + 1) * PAGE).min(to));
    }
    StalePlan {
        runs,
        #[cfg(feature = "diagnostics")]
        why,
        walked,
        passed,
    }
}

fn plan_stale_piece_spans(
    start: usize,
    len: usize,
    copied: &mut [u64],
    pieces: &[(usize, usize)],
    span: (usize, usize),
    now: u64,
    written: &[(usize, u64)],
    subs: &[(usize, u64, u64, u16)],
) -> (Vec<(usize, usize)>, Vec<(usize, usize, bool)>) {
    const KERNEL_PAGE: usize = 4096;
    const SUB_PAGES: usize = PAGE / KERNEL_PAGE;
    let base = start / PAGE;
    let end = start + len;
    let first = pieces[0].0 / PAGE;
    let last = (pieces[pieces.len() - 1].1 - 1) / PAGE;
    let mut writes = written.iter().skip_while(|&&(p, _)| p < first).peekable();
    let mut sub_iter = subs.iter().skip_while(|s| s.0 < first).peekable();
    let mut stale: Vec<(PiecePage, bool)> = Vec::with_capacity(last + 1 - first);
    for page in first..=last {
        let write = match writes.peek() {
            Some(&&(p, w)) if p == page => {
                writes.next();
                w
            }
            _ => 0,
        };
        while sub_iter.peek().is_some_and(|s| s.0 < page) {
            sub_iter.next();
        }
        let sub = sub_iter
            .peek()
            .filter(|s| s.0 == page && s.1 == write && write != 0)
            .map(|s| (s.2, s.3));
        let at = &mut copied[page - base];
        let taken = *at;
        if taken == 0 || write > taken {
            let entry = if let Some((prev_ask, bits)) = sub
                && taken != 0
                && prev_ask <= taken
                && bits != 0
                && bits != u16::MAX
            {
                PiecePage::Sub(bits)
            } else {
                PiecePage::Whole
            };
            stale.push((entry, taken == 0));
            if (page * PAGE).max(start) >= span.0 && ((page + 1) * PAGE).min(end) <= span.1 {
                *at = now;
            }
        } else {
            stale.push((PiecePage::Clean, false));
        }
    }
    let mut runs = Vec::new();
    let mut why = Vec::new();
    for &(a, b) in pieces {
        let mut run: Option<usize> = None;
        let (lo, hi) = (a / PAGE, (b - 1) / PAGE);
        for page in lo..=hi {
            let (kind, first_copy) = stale[page - first];
            match kind {
                PiecePage::Clean => {
                    if let Some(r) = run.take() {
                        push_contiguous_run(&mut runs, (r * PAGE).max(a), (page * PAGE).min(b));
                    }
                }
                PiecePage::Whole => {
                    let (x, y) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(b));
                    if cfg!(feature = "diagnostics") && x < y {
                        why.push((x, y, first_copy));
                    }
                    run.get_or_insert(page);
                }
                PiecePage::Sub(bits) => {
                    let (x, y) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(b));
                    if cfg!(feature = "diagnostics") && x < y {
                        why.push((x, y, first_copy));
                    }
                    if let Some(r) = run.take() {
                        push_contiguous_run(&mut runs, (r * PAGE).max(a), (page * PAGE).min(b));
                    }
                    let mut k = 0usize;
                    while k < SUB_PAGES {
                        if bits & (1 << k) == 0 {
                            k += 1;
                            continue;
                        }
                        let k_start = k;
                        while k < SUB_PAGES && (bits & (1 << k)) != 0 {
                            k += 1;
                        }
                        let sub_from = (page * PAGE + k_start * KERNEL_PAGE).max(a);
                        let sub_to = (page * PAGE + k * KERNEL_PAGE).min(b);
                        push_contiguous_run(&mut runs, sub_from, sub_to);
                    }
                }
            }
        }
        if let Some(r) = run {
            push_contiguous_run(&mut runs, (r * PAGE).max(a), ((hi + 1) * PAGE).min(b));
        }
    }
    (runs, why)
}

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

// The snapshots of a submission's shader-written ranges, and the compare
// that finds what the shaders wrote, run on several threads across ranges.
//
// Both ran range by range on the submitting thread, a range on several
// threads only if it was 16 MiB or more. The ranges left on the CPU's side
// since the big buffers went to the card are small and many: in one run,
// 7,024 declared ranges a frame, 375 MB of them compared after the card
// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
// and 35 ms of comparing, one thread, bound by one core's memory speed.
//
// So a submission's snapshots are noted as it is prepared
// and taken together when its refreshes are done, just before it goes to
// the card ([`take_snapshots`]), and the compares of everything declared
// run together after the card ([`find_all`]), both cut into pieces of
// work of about 1 MiB for a few threads that are kept ([`wide`]). The
// bytes taken and the bytes compared are the same ones: a range's bytes
// cannot change between the moment it is declared and the end of the
// preparing (a declared range is left alone by every refresh, the title's
// own copies write title memory and not the copy, and the card runs the
// lists only afterwards).

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`] / [`wide_for_each`]: pending batches in FIFO
/// order, and the condvar that wakes sleeping workers.
struct Workers {
    batches: Mutex<std::collections::VecDeque<Arc<dyn WideTask>>>,
    more: std::sync::Condvar,
}

/// Type-erased batch whose items are claimed by the caller and the worker pool.
trait WideTask: Send + Sync {
    /// Drains available chunks, stopping between chunks once `stop_when` is zero.
    fn run(&self, stop_when: Option<&AtomicUsize>) -> usize;
    /// True once all items have been claimed, even if some are still running.
    fn exhausted(&self) -> bool;
}

type JobPanic = Box<dyn std::any::Any + Send>;

/// Stores jobs directly, claiming up to four at a time without a per-item lock.
struct WideBatch<T, F> {
    items: Box<[std::cell::UnsafeCell<Option<T>>]>,
    work: F,
    next: AtomicUsize,
    remaining: AtomicUsize,
    done: (Mutex<bool>, std::sync::Condvar),
    panic: Mutex<Option<JobPanic>>,
}

// SAFETY: Each atomic claim returns a unique range, so only its owning thread
// accesses those cells. The items are Send and the work closure is Sync.
unsafe impl<T: Send, F: Sync> Sync for WideBatch<T, F> {}

impl<T: Send, F: Fn(T) + Sync> WideBatch<T, F> {
    fn new(items: Vec<T>, work: F) -> Self {
        let len = items.len();
        Self {
            items: items.into_iter().map(|item| std::cell::UnsafeCell::new(Some(item))).collect(),
            work,
            next: AtomicUsize::new(0),
            remaining: AtomicUsize::new(len),
            done: (Mutex::new(false), std::sync::Condvar::new()),
            panic: Mutex::new(None),
        }
    }

    fn finish_chunk(&self, len: usize) {
        if self.remaining.fetch_sub(len, Ordering::AcqRel) == len {
            let mut done = self.done.0.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
            self.done.1.notify_all();
        }
    }

    fn wait_done(&self) {
        if self.remaining.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut done = self.done.0.lock().unwrap_or_else(|e| e.into_inner());
        let _noted = crate::stall::doing(crate::stall::Doing::WideWait, self.remaining.load(Ordering::Relaxed) as u64);
        while !*done {
            done = self.done.1.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn record_panic(&self, panic: JobPanic) {
        let mut first = self.panic.lock().unwrap_or_else(|e| e.into_inner());
        if first.is_none() {
            *first = Some(panic);
        }
    }
}

impl<T: Send + 'static, F: Fn(T) + Send + Sync + 'static> WideTask for WideBatch<T, F> {
    fn run(&self, stop_when: Option<&AtomicUsize>) -> usize {
        let total = self.items.len();
        let chunk = (total / 16).clamp(1, 4);
        let mut ran = 0;
        while !stop_when.is_some_and(|left| left.load(Ordering::Acquire) == 0) {
            let start = self.next.fetch_add(chunk, Ordering::Relaxed);
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            for slot in &self.items[start..end] {
                // SAFETY: The atomic cursor reserves this chunk for this thread.
                let item = unsafe { (*slot.get()).take() }.expect("unclaimed item");
                let _zone = larp_tracy::zone!("refresh job");
                if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.work)(item))) {
                    self.record_panic(panic);
                }
            }
            let len = end - start;
            self.finish_chunk(len);
            ran += len;
        }
        ran
    }

    fn exhausted(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.items.len()
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// This thread's calls of [`wide`] are counted apart ([`wide_behind`]).
    static WIDE_BEHIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The calling thread's calls of [`wide`] are counted apart from the
/// submitting side's ([`WIDE_POOL`]: the thread that lands flights).
pub(crate) fn wide_behind() {
    #[cfg(feature = "diagnostics")]
    WIDE_BEHIND.with(|b| b.set(true));
}

/// Since the last frame-rate line, of [`wide`] calls of more than one job:
/// calls of the submitting side and their wall time (microseconds), the
/// time those callers waited for the kept threads after their own jobs;
/// the same for calls from behind ([`wide_behind`]); jobs of another call
/// run by a caller.
#[cfg(feature = "diagnostics")]
static WIDE_POOL: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`WIDE_POOL`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_stats() -> [u64; 7] {
    std::array::from_fn(|i| WIDE_POOL[i].swap(0, Ordering::Relaxed))
}

/// Peeks the first non-exhausted batch in `batches`, popping any exhausted head
/// batches in O(1) amortized time.
fn peek_batch(
    batches: &mut std::collections::VecDeque<Arc<dyn WideTask>>,
) -> Option<Arc<dyn WideTask>> {
    while batches.front().is_some_and(|b| b.exhausted()) {
        batches.pop_front();
    }
    batches.front().cloned()
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        batches: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
    });
    STARTED.call_once(|| {
        let n = (crate::host::effective_frame_threads() / 4).clamp(2, 6);
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("larp-wide-{i}")).spawn(move || {
                crate::host::frame_thread();
                let workers = WORKERS.get().expect("made above");
                loop {
                    let batch = {
                        let mut batches = workers.batches.lock().unwrap_or_else(|e| e.into_inner());
                        let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                        loop {
                            if let Some(batch) = peek_batch(&mut batches) {
                                break batch;
                            }
                            batches = workers.more.wait(batches).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    batch.run(None);
                }
            });
        }
    });
    workers
}

/// Runs `work` over each item in `items` on the kept threads and on this one,
/// returning once all items have finished. The caller resumes the first
/// job panic once the batch has completed.
pub(crate) fn wide_for_each<T: Send + 'static, F: Fn(T) + Send + Sync + 'static>(
    items: Vec<T>,
    work: F,
) {
    let _zone = larp_tracy::zone!("refreshes spread over threads");
    if items.len() < 2 {
        for item in items {
            work(item);
        }
        return;
    }
    #[cfg(feature = "diagnostics")]
    let behind = WIDE_BEHIND.with(|b| b.get());
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();

    let workers = workers();
    let batch = Arc::new(WideBatch::new(items, work));
    let task: Arc<dyn WideTask> = batch.clone();
    workers.batches.lock().unwrap_or_else(|e| e.into_inner()).push_back(task.clone());
    workers.more.notify_all();

    while batch.remaining.load(Ordering::Acquire) > 0 {
        let next = peek_batch(&mut workers.batches.lock().unwrap_or_else(|e| e.into_inner()));
        let Some(head) = next else {
            break;
        };
        let foreign = !Arc::ptr_eq(&head, &task);
        let _ran = head.run(foreign.then_some(&batch.remaining));
        #[cfg(feature = "diagnostics")]
        if foreign && _ran > 0 {
            WIDE_POOL[6].fetch_add(_ran as u64, Ordering::Relaxed);
        }
    }

    #[cfg(feature = "diagnostics")]
    let ran = started.elapsed();
    batch.wait_done();
    #[cfg(feature = "diagnostics")]
    {
        let at = if behind { 3 } else { 0 };
        WIDE_POOL[at].fetch_add(1, Ordering::Relaxed);
        WIDE_POOL[at + 1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        WIDE_POOL[at + 2].fetch_add(started.elapsed().saturating_sub(ran).as_micros() as u64, Ordering::Relaxed);
    }
    if let Some(panic) = batch.panic.lock().unwrap_or_else(|e| e.into_inner()).take() {
        std::panic::resume_unwind(panic);
    }
}

/// Runs `jobs` through the same chunked pool as typed batches.
fn wide(jobs: Vec<Job>) {
    wide_for_each(jobs, |job| job());
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
#[allow(dead_code)]
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// The snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// When a submission's refreshes are done and before its lists go to the
/// card: takes the snapshots [`Shadow::writing`] noted.
pub(crate) fn take_snapshots() {
    let _zone = larp_tracy::zone!("snapshots of ranges shaders may write");
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    RACE[6].fetch_add(snaps.len() as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), 9);
    #[cfg(feature = "diagnostics")]
    SNAP_STATS[8].fetch_add(1, Ordering::Relaxed);
    wide_for_each(copy_groups(snaps), |group| {
        for (src, dst, len) in group {
            // SAFETY: the caller's ranges: a host copy's mapping and
            // its snapshot, which do not overlap.
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
        }
    });
}

/// Diagnostics, since the last frame-rate line: refreshes around declared
/// ranges ([`Shadow::update`]) and the gaps they refreshed.
#[cfg(feature = "diagnostics")]
static GAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`GAPS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn gaps_stats() -> [u64; 2] {
    std::array::from_fn(|i| GAPS[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics, since the last frame-rate line, of [`Shadow::writing`]:
/// calls (0), declared ranges they found in the copy (1), microseconds
/// waiting for the lock of `pending` (2), of the flights' counts (3), of
/// `before` (4), (5 unused); snapshot buffers made (6) and
/// the microseconds that took (7); [`take_snapshots`] calls (8) and their
/// microseconds (9); bytes noted for snapshots (10); flights' counted
/// ranges the calls found (11); calls that found the snapshot's memory
/// without `before`'s lock (12).
#[cfg(feature = "diagnostics")]
static SNAP_STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// [`SNAP_STATS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn snap_stats() -> [u64; 13] {
    std::array::from_fn(|i| SNAP_STATS[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics: adds the microseconds since its start to [`SNAP_STATS`]'s
/// slot when dropped.
#[cfg(feature = "diagnostics")]
struct Timed(std::time::Instant, usize);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        SNAP_STATS[self.1].fetch_add(self.0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// `m` locked; with diagnostics, the time spent waiting for it (only when
/// it was held) counted in [`SNAP_STATS`]'s slot `slot`.
fn locked<T>(m: &Mutex<T>, slot: usize) -> std::sync::MutexGuard<'_, T> {
    match m.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            #[cfg(feature = "diagnostics")]
            let waiting = std::time::Instant::now();
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            SNAP_STATS[slot].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(not(feature = "diagnostics"))]
            let _ = slot;
            g
        }
    }
}

/// `copies` (from, to, bytes) grouped into pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_groups(copies: Vec<(usize, usize, usize)>) -> Vec<Vec<(usize, usize, usize)>> {
    let mut groups: Vec<Vec<(usize, usize, usize)>> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                groups.push(std::mem::take(&mut group));
                bytes = 0;
            }
        }
    }
    if !group.is_empty() {
        groups.push(group);
    }
    groups
}

/// For each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let _zone = larp_tracy::zone!("what shaders wrote: find changed pieces");
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            if shadow.mapped {
                mapped_read(1, to.saturating_sub(from));
            }
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => {
                    if from < to {
                        let id = shadow.id;
                        race(4, || format!("copy {id}: compare of {address:#x}..{end:#x} found no snapshot"));
                    }
                    (0, 0, 0, 0, 0)
                }
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let mut groups: Vec<Vec<Part>> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                groups.push(std::mem::take(&mut group));
                bytes = 0;
            }
        }
    }
    if !group.is_empty() {
        groups.push(group);
    }
    let found: Arc<Mutex<Found>> = Arc::default();
    let found_work = found.clone();
    wide_for_each(groups, move |group| {
        let mut mine: Found = Vec::with_capacity(group.len());
        for (data, before, start, from, to, which, place) in group {
            let mut pieces = Vec::new();
            let mut at = from;
            while at < to {
                let n = (PIECE - (start + at) % PIECE).min(to - at);
                // SAFETY: inside the copy's mapping and its snapshot
                // (which holds the copy's bytes at the copy's offsets);
                // nothing writes either while a submission's results
                // are compared.
                let (now, old) = unsafe {
                    (
                        std::slice::from_raw_parts((data + at) as *const u8, n),
                        std::slice::from_raw_parts((before + at) as *const u8, n),
                    )
                };
                if now != old {
                    pieces.push((at, n));
                }
                at += n;
            }
            mine.push((which, place, pieces));
        }
        found_work.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
    });
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search ([`CARD_LEAST`]); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    cold_skip_log(frames);
    #[cfg(feature = "diagnostics")]
    {
        let s = STORED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
        if s[0] > 0.0 {
            tracing::debug!(
                "what the card changed, stored into title memory per frame: {:.1} stores of {:.1} runs, {:.1} KB stored \
                 of {:.1} KB from each store's first run to its last",
                s[0],
                s[1],
                s[3] / 1024.0,
                s[2] / 1024.0,
            );
        }
    }
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::debug!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (the card would look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

/// What [`Shadow::copy_back_with`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in ([`merge_piece`])
/// and `host` takes the result. The stretch's offset in the piece, with
/// `runs` (scratch) holding the runs to store, as offsets in the stretch
/// (the bytes are `title`'s); none if nothing differs or title memory is
/// not there.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<usize> {
    // From the first byte that differs to the last: title memory is read
    // there only (a shader that sets a few words of a piece cost a read, a
    // walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn (a title write after the read marks its page written,
    // and the copy's next refresh takes it).
    runs.clear();
    merge_piece(host, old, title, 0, runs);
    host.copy_from_slice(title);
    (!runs.is_empty()).then_some(first)
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, eight at a time while they last.
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
pub(crate) static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Of them, copies of memory the GPU owns ([`Shadow::owned`]): how many,
/// their buffers' bytes in the card's memory, and how many are windows
/// outside buffers.
static OWNED_LIVE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// For the reservations' lines: [`OWNED_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn owned_copies() -> [u64; 3] {
    std::array::from_fn(|i| OWNED_LIVE[i].load(Ordering::Relaxed))
}

/// For the alias pool's line (`crate::regions::log_pool`): the copies of
/// memory the GPU owns that start in `[from, to)` and are not taken
/// buffers' ([`Shadow::owned`]), each once: its title memory (start,
/// length) and whether it is a window outside buffers. Read only.
#[cfg(feature = "diagnostics")]
pub(crate) fn owned_in(from: u64, to: u64) -> Vec<(u64, u64, bool)> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let mut add = |s: &Arc<Shadow>| {
        if s.owned && !s.taken && !s.fed && !s.pieces && s.uploaded.is_none() && seen.insert(Arc::as_ptr(s) as usize) {
            out.push((s.start, s.len, s.window));
        }
    };
    for entry in buffers().range((from, 0)..(to, 0)) {
        if let Some(s) = &entry.1.shadow {
            add(s);
        }
    }
    for s in LOOSE.read().unwrap_or_else(|e| e.into_inner()).range((from, 0)..(to, 0)) {
        add(s.1);
    }
    out
}

/// Of them, copies of taken buffers of the write-combined heap
/// ([`Shadow::taken`]): how many, and their buffers' bytes in the card's
/// memory.
static TAKEN_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the write-combined heap's lines: [`TAKEN_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn taken_copies() -> [u64; 2] {
    std::array::from_fn(|i| TAKEN_LIVE[i].load(Ordering::Relaxed))
}

/// Copies of buffer objects of `crate::bufobj` ([`Shadow::uploaded_copy`]): how
/// many, and their buffers' bytes in the card's memory. Not among
/// [`OWNED_LIVE`].
static UPLOADED_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the buffer objects' lines: [`UPLOADED_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn uploaded_copies() -> [u64; 2] {
    std::array::from_fn(|i| UPLOADED_LIVE[i].load(Ordering::Relaxed))
}

impl Drop for Shadow {
    fn drop(&mut self) {
        // Never counted (`Shadow::pieces`).
        if self.pieces {
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        let window = self.window;
        if self.mapped {
            MAPPED[0].fetch_sub(self.len, Ordering::Relaxed);
        }
        if self.uploaded.is_some() {
            UPLOADED_LIVE[0].fetch_sub(1, Ordering::Relaxed);
            UPLOADED_LIVE[1].fetch_sub(self.len.next_multiple_of(1 << 16), Ordering::Relaxed);
        } else if self.fed {
            // Not among the copies of memory the GPU owns.
        } else if self.owned {
            OWNED_LIVE[0].fetch_sub(1, Ordering::Relaxed);
            OWNED_LIVE[1].fetch_sub(self.len.next_multiple_of(1 << 16), Ordering::Relaxed);
            if window {
                OWNED_LIVE[2].fetch_sub(1, Ordering::Relaxed);
            }
            if self.taken {
                TAKEN_LIVE[0].fetch_sub(1, Ordering::Relaxed);
                TAKEN_LIVE[1].fetch_sub(self.len.next_multiple_of(1 << 16), Ordering::Relaxed);
            }
        } else if self.card.is_none() && !window && !self.mapped && self.len.next_multiple_of(1 << 16) < CARD_LEAST {
            SMALL[0].fetch_sub(1, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; and the windows
/// asked for without a length (root views) and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 7] {
    let mut out = [0u64; 7];
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later. A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for the RAM-dependent timeout and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
fn pressure_idle_ms(ram_idle_ms: u64, card: Option<crate::cardmem::Figures>) -> u64 {
    match card {
        Some(f) if f.over_budget() => ram_idle_ms.min(1_000),
        Some(f) if f.budget != 0 && f.used > f.target() => ram_idle_ms.min(2_000),
        _ => ram_idle_ms,
    }
}

pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let card = crate::cardmem::figures();
    let_go_idle_with(
        &LOOSE,
        &CARDED,
        crate::host::sample_shadow_ram,
        |s, idle_ms| {
            let idle_ms = pressure_idle_ms(idle_ms, card);
            // A window of memory the GPU owns holds its bytes alone: kept.
            !s.owned && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
        },
        |s, idle_ms| {
            let idle_ms = pressure_idle_ms(idle_ms, card);
            !s.owned
                && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                && crate::host::references(&s.buffer) == 1
                // An off-grid descriptor can keep just an alias alive.
                && s.lines.as_ref().is_none_or(|lines| {
                    lines.made.try_lock().is_ok_and(|made| {
                        made.iter().all(|(_, alias)| crate::host::references(alias) == 1)
                    })
                })
        },
        retire_idle,
    );
}

// Adapted from ExzoTikStyle's LarpCity #6291, based on ZerefDragnee1l's #3987.
#[cfg_attr(not(test), allow(dead_code))]
fn let_go_idle_from<T>(
    loose: &RwLock<BTreeMap<(u64, u64), Arc<T>>>,
    carded: &Mutex<Vec<std::sync::Weak<T>>>,
    sample: impl FnOnce(bool) -> Option<u64>,
    idle: impl Fn(&T, u64) -> bool,
    retire: impl FnOnce(Vec<Arc<T>>),
) {
    let_go_idle_with(loose, carded, sample, |_, _| true, idle, retire);
}

fn let_go_idle_with<T>(
    loose: &RwLock<BTreeMap<(u64, u64), Arc<T>>>,
    carded: &Mutex<Vec<std::sync::Weak<T>>>,
    sample: impl FnOnce(bool) -> Option<u64>,
    pre_idle: impl Fn(&T, u64) -> bool,
    idle: impl Fn(&T, u64) -> bool,
    retire: impl FnOnce(Vec<Arc<T>>),
) {
    // Only a hint for sampling. Even an empty sweep can reopen the optional
    // RAM floor gate. Never hold a window lock across the system query.
    let have_windows = !loose.read().unwrap_or_else(|e| e.into_inner()).is_empty();
    let available = sample(have_windows);
    if !have_windows {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(available);
    // Pre-filter under the shared read lock so active sweeps never stall
    // recording threads on `LOOSE.write()` when zero windows are eligible,
    // and only candidate keys are re-verified under the exclusive write lock.
    let candidates: Vec<_> = {
        let map = loose.read().unwrap_or_else(|e| e.into_inner());
        map.iter()
            .filter(|(_, s)| Arc::strong_count(s) == 1 && pre_idle(s, idle_ms))
            .map(|(key, _)| *key)
            .collect()
    };
    let gone: Vec<_> = if candidates.is_empty() {
        Vec::new()
    } else {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = loose.write().unwrap_or_else(|e| e.into_inner());
        candidates
            .into_iter()
            .filter_map(|key| {
                if map.get(&key).is_some_and(|s| Arc::strong_count(s) == 1 && idle(s, idle_ms)) {
                    map.remove(&key)
                } else {
                    None
                }
            })
            .collect()
    };
    if !gone.is_empty() {
        retire(gone);
    }
    // Periodically reap dropped Weak<Shadow> entries from CARDED even when
    // card_dirty takes its lock-free O(1) fast path (LarpCity #5646).
    if let Ok(mut carded) = carded.try_lock() {
        carded.retain(|weak| weak.strong_count() > 0);
    }
}

fn retire_idle(gone: Vec<Arc<Shadow>>) {
    let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
    crate::host::trail(|| {
        format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
    });
    LET_GO[0].fetch_add(went as u64, Ordering::Relaxed);
    LET_GO[1].fetch_add(bytes, Ordering::Relaxed);
    crate::host::Host::retire_idle_shadows(gone);
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Bytes from a title address to the end of the host buffer: a copy in
    /// the card's memory is made on 64 KiB ([`Shadow::owned_copy`],
    /// [`Shadow::uploaded_copy`]), so a view the host wants on 256 bytes
    /// has room past the title's last byte.
    pub(crate) fn room(&self, address: u64) -> u64 {
        let width = if self.owned { self.len.next_multiple_of(1 << 16) } else { self.len };
        (self.start + width).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// The copy's own number (see the field).
    #[allow(dead_code)]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// An answer of [`find`] the bind path kept (`crate::draw`) is used again: a window's use is noted
    /// as [`loose`] notes each ask, so that [`let_go_idle`] lets it go only
    /// after the idle time from its last use.
    pub(crate) fn used_again(&self) {
        if self.window {
            crate::host::note_used(&self.used);
        }
    }

    /// A use by `list` of `len` bytes at `address` of a copy it asked for
    /// already ([`Shadow::refresh`]) with nothing emptied since
    /// (`HostList::refresh_key`): the list holds the copy and brings it up
    /// to date, so what is left of the ask is the window's use noted
    /// ([`Shadow::used_again`]) and, for a buffer object's copy, the list's
    /// use of it while a write lock on it is open (a lock may open between
    /// two uses).
    pub(crate) fn used_by(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        self.place.asked(ask.who());
        self.used_again();
        if let Some(object) = &self.uploaded
            && object.lock_open()
            && list.note_open_use(object)
        {
            #[cfg(feature = "diagnostics")]
            crate::bufobj::rings::used(object, address, len, len.min(self.start + self.len - address), ask.who_words());
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (address, len, ask);
    }

    /// Whether the copy is a window of memory in no known buffer.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn window(&self) -> bool {
        self.window
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset. `ask`: who asks,
    /// and what the title declared (diagnostics, `crate::askwhy`).
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        let _zone = larp_tracy::zone_fine!("mirror: refresh asked");
        self.place.asked(ask.who());
        // The layer's card buffer: only held.
        if self.owned {
            self.owned_use(list, address, len, ask);
            return;
        }
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize, ask);
    }

    /// Diagnostics (the bind path's repeat check, `crate::draw`): whether
    /// [`Shadow::refresh`] of `len` bytes at `address` in `list` would push
    /// nothing now: the list asked it since its refreshes were last emptied,
    /// or holds this copy whose card buffer is the layer's.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(self: &Arc<Self>, list: &HostList, address: u64, len: u64) -> bool {
        if self.owned {
            return list.holds_copy(self);
        }
        let len = len.min(self.start + self.len - address);
        list.refresh_asked(self, address as usize, len as usize)
    }

    /// Whether the copy's card buffer is the layer's own (memory the GPU
    /// owns, a buffer of pieces, and unlike [`Shadow::owned`] also a buffer
    /// object's copy and the fed heap): what a list needs of it is only
    /// that the list holds it ([`Shadow::owned_use`]).
    pub(crate) fn only_held(&self) -> bool {
        self.owned
    }

    pub(crate) fn has_uploaded(&self) -> bool {
        self.uploaded.is_some()
    }

    /// An ask of `list` for `asked` bytes at `address` (by `ask`) of a copy
    /// whose card buffer is the layer's ([`Shadow::only_held`]): nothing to
    /// bring up to date; the copy, and with it its buffer, lives until the
    /// list is reset, and the submission's plan counts it as read by the
    /// list (`HostList::hold_copy`, once per list). Whether this was the
    /// list's first hold of it. A buffer object's copy also notes the use
    /// if a write lock on the object is open now: a list's read of it under
    /// an open lock is asked here, or follows an ask in the same list made
    /// while that lock was open (`crate::bufobj::opened`).
    pub(crate) fn owned_use(self: &Arc<Self>, list: &HostList, address: u64, asked: u64, ask: crate::askwhy::Ask) -> bool {
        let len = asked.min(self.start + self.len - address);
        let first = list.hold_copy(self);
        // A buffer object's copy: its truth is title memory, which is not
        // the GPU's. A list that uses it while a write lock on it is open is
        // noted (the open-lock count), and the first use of each list said
        // to the open-lock diagnostic of the two watched rings.
        if let Some(object) = &self.uploaded {
            if object.lock_open() && list.note_open_use(object) {
                #[cfg(feature = "diagnostics")]
                crate::bufobj::rings::used(object, address, asked, len, ask.who_words());
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (address, len, asked, ask);
            return first;
        }
        // The fed heap: its truth is title memory, not the GPU's. With the
        // feed's check the list notes the read, for its submission.
        if self.fed {
            #[cfg(feature = "diagnostics")]
            if crate::heapfeed::check_on() {
                list.fed_read(address, len, ask);
            }
            return first;
        }
        #[cfg(feature = "diagnostics")]
        crate::regions::kept(address as usize, len as usize);
        #[cfg(not(feature = "diagnostics"))]
        let _ = (address, len);
        first
    }

    /// Brings exactly `len` bytes at `address` up to date when `list` is
    /// submitted, copied whole from title memory with nothing asked of the
    /// guards or the write watch ([`Shadow::take_exact`]): a root view read
    /// by the engine's size (`crate::rootsize`). Keeps the copy alive until
    /// the list is reset.
    pub(crate) fn refresh_exact(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        let _zone = larp_tracy::zone_fine!("mirror: exact refresh asked");
        self.place.asked(ask.who());
        if self.owned {
            self.owned_use(list, address, len, ask);
            return;
        }
        let len = len.min(self.start + self.len - address);
        list.defer_exact(self, address as usize, len as usize, ask);
    }

    /// The host buffer's bytes and its creation flags: what every buffer
    /// view made on it is bounded and typed by. Asked of the host once, a
    /// call into it otherwise at every view.
    pub(crate) fn host_shape(&self) -> (u64, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS) {
        *self.host_shape.get_or_init(|| {
            // SAFETY: a live buffer.
            let d = unsafe { self.buffer.GetDesc() };
            (d.Width, d.Flags)
        })
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        Shadow::new_with_tracking(buffer, data, gpu, start, len, true)
    }

    fn new_with_tracking(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
        track_pages: bool,
    ) -> Shadow {
        let (copied, verified) = if track_pages && len > 0 {
            let pages = ((start + len).div_ceil(PAGE as u64) - start / PAGE as u64) as usize;
            let chunks = pages.div_ceil(cold_skip::CHUNK_PAGES);
            (vec![0; pages], vec![0; chunks])
        } else {
            (Vec::new(), Vec::new())
        };
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            buffer,
            host_shape: std::sync::OnceLock::new(),
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(copied),
            verified: Mutex::new(verified),
            clean_spans: Mutex::default(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            has_pending: AtomicBool::new(false),
            flights: Mutex::default(),
            before: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            seen: AtomicU64::new(u64::MAX),
            window: false,
            mapped: false,
            owned: false,
            taken: false,
            pieces: false,
            fed: false,
            lines: None,
            uploaded: None,
            object_direct: None,
            readback: None,
            held: Default::default(),
            slab: None,
            place: crate::cardmem::placeline::Mark::new(),
        }
    }

    /// The host copy object of a buffer of pieces (`crate::pieces`):
    /// `buffer` holds the pieces at addresses `[start, start + len)` (`start`
    /// on 64 KiB), and the copy is memory the GPU owns, as
    /// [`Shadow::owned_copy`]'s, with no page of it noted and not counted
    /// with the copies.
    pub(crate) fn pieces(buffer: ID3D12Resource, start: u64, len: u64) -> Shadow {
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, 0);
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        shadow.len = len;
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.pieces = true;
        shadow
    }

    /// Whether this is a buffer of pieces (`crate::pieces`).
    pub(crate) fn pieces_buffer(&self) -> bool {
        self.pieces
    }

    /// The host copy of `[start, start + len)`, memory the GPU owns
    /// (`crate::regions::owned`): a buffer in the card's memory of the
    /// copy's size on 64 KiB, made zeroed, that no CPU maps. Shaped as a
    /// copy so that everything that binds, views or keeps one works on it
    /// unchanged; what copies does nothing ([`Shadow::refresh`],
    /// [`Shadow::gpu_writes`], [`Shadow::update`]).
    ///
    /// A buffer of the title's alias pool is placed in the pool's heap
    /// where its host copies share memory (`crate::poolheap`): its bytes
    /// are then another resource's outside its own passes, as on the
    /// console, and it is not zeroed. Another copy of 1 MiB or less is
    /// placed in a heap shared with other such copies, in a range never
    /// placed before (`crate::ownedslab`), so it is still zeroed.
    fn owned_copy(start: u64, len: u64, window: bool) -> Option<Shadow> {
        let size = len.next_multiple_of(1 << 16);
        let pooled = if window { None } else { crate::poolheap::buffer_where(start as usize, size) }.and_then(|place| {
            let buffer = match &place {
                crate::poolheap::Where::Placed(heap, offset) => host()?
                    .owned_title_buffer(size, Some((heap, *offset)))
                    .filter(|buffer| crate::poolheap::hold(buffer, heap)),
                crate::poolheap::Where::Tiled(heap, tiles) => host()?
                    .owned_title_buffer_reserved(size)
                    .filter(|buffer| crate::poolheap::map(buffer, heap, tiles)),
            };
            if buffer.is_none() {
                crate::poolheap::refused();
            }
            buffer
        });
        // Else placed with other copies (`crate::ownedslab`), zeroed as a
        // committed buffer is.
        let mut slab = None;
        let pooled = pooled.or_else(|| {
            let (heap, offset, placed) = crate::ownedslab::place(size)?;
            let buffer = host()?
                .owned_title_buffer(size, Some((&heap, offset)))
                .filter(|buffer| crate::poolheap::hold(buffer, &heap))?;
            slab = Some(placed);
            Some(buffer)
        });
        let buffer = match pooled {
            Some(buffer) => buffer,
            None => host()?.owned_title_buffer(size, None)?,
        };
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}, the GPU's"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new_with_tracking(buffer, std::ptr::null_mut(), gpu, start, len, false);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.owned = true;
        shadow.slab = slab;
        shadow.taken = !window && crate::regions::in_taken(start as usize, len as usize);
        OWNED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        OWNED_LIVE[1].fetch_add(size, Ordering::Relaxed);
        if window {
            OWNED_LIVE[2].fetch_add(1, Ordering::Relaxed);
        }
        if shadow.taken {
            TAKEN_LIVE[0].fetch_add(1, Ordering::Relaxed);
            TAKEN_LIVE[1].fetch_add(size, Ordering::Relaxed);
            shadow.readback = crate::copyback::readbacks::of(start as usize, len as usize);
        }
        tracing::trace!(
            start = format_args!("{start:#x}"),
            len,
            window,
            "host copy: of memory the GPU owns, made in the card's memory"
        );
        Some(shadow)
    }

    /// Whether the memory is the GPU's (`crate::regions::owned`): the
    /// copy is the only holder of its bytes, in the card's memory. Not a
    /// buffer object's copy ([`Shadow::uploaded_copy`]) nor the fed heap
    /// ([`Shadow::fed_copy`]): they have that shape, but title memory holds
    /// their bytes too, and the layer's readers read them there.
    pub(crate) fn owned(&self) -> bool {
        self.owned && self.uploaded.is_none() && !self.fed
    }

    /// The title's graphics heap fed (`crate::heapfeed`): a buffer in the
    /// card's memory of the heap's title buffer's size on 64 KiB, made
    /// zeroed, that no CPU maps, placed over a host heap of its own
    /// ([`Shadow::on_element`] places more in it). Shaped as [`Shadow::owned_copy`]'s, so that
    /// everything that binds, views or keeps a copy works on it unchanged:
    /// nothing refreshes it, guards it, compares it or copies it back
    /// ([`Shadow::refresh`], [`Shadow::gpu_writes`], [`Shadow::update`]);
    /// its bytes go up from title memory through the feed. Not counted with
    /// the copies of memory the GPU owns.
    fn fed_copy(start: u64, len: u64) -> Option<Shadow> {
        let size = len.next_multiple_of(1 << 16);
        let host = host()?;
        // `LARP_HEAP_DIRECT=1` (opt-in, default off): in card memory the CPU
        // maps, announcements written in place (`crate::heapfeed`); else, or
        // where that cannot be had, the card's own memory fed through the
        // copy queue.
        let mapped = crate::heapfeed::direct_wanted()
            .then(|| host.uav_buffer_in_mapped_heap(crate::hostmem::Pool::FedHeap, size))
            .flatten();
        let (buffer, heap, mapped) = match mapped {
            Some((buffer, heap, data)) => (buffer, heap, data as usize),
            None => {
                let (buffer, heap) = host.uav_buffer_in_heap(crate::hostmem::Pool::FedHeap, size)?;
                (buffer, heap, 0)
            }
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new_with_tracking(buffer, std::ptr::null_mut(), gpu, start, len, false);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.fed = true;
        shadow.lines = Some(Lines { heap, bytes: size, made: Mutex::new(Vec::new()), mapped });
        Some(shadow)
    }

    /// The fed heap's bytes as the CPU maps them, when they are in card
    /// memory the CPU maps ([`Shadow::fed_copy`], `LARP_HEAP_DIRECT`).
    pub(crate) fn fed_mapping(&self) -> Option<*mut u8> {
        self.lines.as_ref().map(|l| l.mapped).filter(|&m| m != 0).map(|m| m as *mut u8)
    }

    /// Whether the copy's bytes can be had in a buffer on another element
    /// grid ([`Shadow::on_element`]): the fed heap.
    pub(crate) fn has_grids(&self) -> bool {
        self.lines.is_some()
    }

    /// A host buffer showing the copy's bytes in which title address
    /// `address` lies a whole number of `element`s from the buffer's first
    /// byte: the buffer, the offset of `address` in it, and its bytes.
    /// `None` if the copy has no such buffer.
    ///
    /// A host typed buffer view begins a whole number of elements into its
    /// buffer (`FirstElement`); the console's begins at any address on 4
    /// bytes. The title's views of 12-byte elements (R32G32B32: the entity
    /// boxes `CS_ShadowTileClassify` reads, which the title puts on a
    /// transient page on 16 bytes each frame) are so on an element of the
    /// copy's buffer one time in three, and the other two the view read
    /// nothing. A buffer placed in the same host heap 64 KiB further moves
    /// the grid by 65,536 mod 12 = 4 bytes, so a buffer from the heap's 0th,
    /// 1st or 2nd line has such a view on an element.
    ///
    /// The fed heap's copy is placed over a heap of the layer's for this
    /// ([`Shadow::fed_copy`]), and a loose window over a heap of its own
    /// ([`window_mirror`]): the buffers from its later lines take no
    /// memory and show the copy's bytes, which
    /// reach the card through the copy's own buffer alone (the feed's
    /// copies, in submissions of their own ahead of the lists'; shaders'
    /// writes). No aliasing barrier is recorded between a list's write
    /// through the copy's buffer and its read of the same bytes through
    /// one of these, which D3D12 asks for of overlapping placed resources
    /// within one submission: the host is taken to read a buffer's bytes
    /// where they lie.
    ///
    /// A view in the heap's first line (or its first two, where its bytes
    /// lie 8 past an element) has no line below it to start from, and is
    /// left null. Loose windows carry a heap of their own with the same
    /// alias lines ([`window_mirror`], issue #266). Any other copy without
    /// one is a buffer of its own with no heap to place in: its views off
    /// its elements are left null. Unordered views off an element are not
    /// made here at all (`crate::descriptor::host` `buffer_uav`).
    pub(crate) fn on_element(&self, address: u64, element: u64) -> Option<(ID3D12Resource, u64, u64)> {
        let lines = self.lines.as_ref()?;
        if element == 0 {
            return None;
        }
        let offset = address.checked_sub(self.start)?;
        let line = 1u64 << 16;
        // 65,536 mod `element` repeats within `element` lines; line 0 is the
        // copy's own buffer.
        let k = (1..element).find(|&k| k * line <= offset && (offset - k * line).is_multiple_of(element))?;
        let from = k * line;
        if from >= lines.bytes {
            return None;
        }
        let bytes = lines.bytes - from;
        let mut made = lines.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buffer) = made.iter().find(|m| m.0 == k) {
            return Some((buffer.1.clone(), offset - from, bytes));
        }
        let buffer = host()?.uav_buffer_from(&lines.heap, from, bytes)?;
        crate::host::name(&buffer, || {
            format!("the title's graphics heap fed in the card's memory from {from:#x}, for typed views on an element")
        });
        tracing::debug!(
            "fed graphics heap: a buffer of {} MB placed at {from:#x} of its host heap of {} MB for typed buffer views of \
             {element}-byte elements on its element grid",
            bytes >> 20,
            lines.bytes >> 20
        );
        made.push((k, buffer.clone()));
        Some((buffer, offset - from, bytes))
    }

    /// Whether this is the fed heap ([`Shadow::fed_copy`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed
    }

    /// Whether what shaders write stays in the host buffer with nothing to
    /// declare, compare or copy back: the fed heap (its card buffer holds
    /// the card's writes alone).
    pub(crate) fn writes_stay(&self) -> bool {
        self.fed
    }

    /// The readback object this is the copy of (`crate::copyback`).
    pub(crate) fn readback(&self) -> Option<&Arc<crate::copyback::readbacks::Readback>> {
        self.readback.as_ref()
    }

    /// Whether this is the copy of a buffer object of `crate::bufobj`'s
    /// class ([`Shadow::uploaded_copy`]).
    pub(crate) fn uploaded(&self) -> bool {
        self.uploaded.is_some()
    }

    /// Diagnostics (the bind path's repeat check, `crate::draw`): the buffer
    /// object this is the copy of.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn object(&self) -> Option<&Arc<crate::bufobj::Object>> {
        self.uploaded.as_ref()
    }

    /// The copy of the buffer object `object` (`crate::bufobj`): as
    /// [`Shadow::owned_copy`]'s, a buffer in the card's memory of the
    /// object's size on 64 KiB, made zeroed, optionally CPU-mapped; counted
    /// apart from the copies of memory the GPU owns.
    fn uploaded_copy(object: Arc<crate::bufobj::Object>) -> Option<Shadow> {
        let (start, len) = (object.start as u64, object.len as u64);
        let size = len.next_multiple_of(1 << 16);
        // `LARP_OBJECT_DIRECT=1` (opt-in, default off): in card memory the CPU
        // maps, written in place at first use and closes ([`objdirect`]); else, or where it
        // cannot be made, as before.
        let direct = if crate::bufobj::direct_wanted() {
            host()?.card_mapped_buffer_as(crate::hostmem::Pool::Copies, size, true).filter(|(_, map)| !map.is_null())
        } else {
            None
        };
        let (buffer, object_direct, slab) = match direct {
            Some((buffer, map)) => (buffer, Some(Box::new(objdirect::Direct::new(map))), None),
            None => match crate::ownedslab::shadow_buffer(size, false) {
                Some((buffer, placed)) => (buffer, None, Some(placed)),
                None => (host()?.uav_buffer(crate::hostmem::Pool::Copies, size)?, None, None),
            },
        };
        crate::host::name(&buffer, || format!("buffer object {start:#x}+{len:#x}, uploaded"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new_with_tracking(buffer, std::ptr::null_mut(), gpu, start, len, false);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.uploaded = Some(object);
        shadow.object_direct = object_direct;
        shadow.slab = slab;
        UPLOADED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        UPLOADED_LIVE[1].fetch_add(size, Ordering::Relaxed);
        Some(shadow)
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    #[track_caller]
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let _zone = larp_tracy::zone_fine!("mirror: shader writes declared");
        self.place.wrote();
        // The fed heap: what shaders write stays in its card buffer, and
        // nothing comes back (the title's CPU reads none of it). The list
        // holds it, as any copy it uses.
        if self.fed {
            list.hold_copy(self);
            return;
        }
        let len = len.min(self.left(address));
        // A buffer object's copy: shaders writing it is a fault of the
        // class's rule. The object leaves the class (mirrored from its next
        // lookup); what these shaders write stays in this copy.
        if let Some(object) = &self.uploaded {
            object.leave(crate::bufobj::Leave::ShaderWrites);
            list.hold_copy(self);
            return;
        }
        // Memory the GPU owns: what shaders write stays in the copy; of a
        // readback object it is copied back behind the submission.
        if self.owned {
            if self.pieces {
                crate::pieces::gpu_written(address, len);
            }
            list.hold_copy(self);
            if self.readback.is_some() {
                list.note_readback(self, address as usize, len as usize);
            }
            #[cfg(feature = "diagnostics")]
            crate::regions::unbacked(address as usize, len as usize);
            return;
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission: a card copy of a flight writes `[address, address +
    /// len)` of this copy from another copy's bytes (`crate::host`'s
    /// refreshes done on the card, its `Closed` ranges). As [`Shadow::writing`]
    /// for refreshes (they leave the range alone until the flight lands)
    /// and for the flights' counts, but with no snapshot: nothing of such a
    /// range is put back into title memory, and the title's bytes are not
    /// put in beside it either ([`Shadow::merge_under_writes`]: the card
    /// copy would write over them).
    ///
    /// Five runs: these ranges were declared with `writing`, and in
    /// windows mapped in the card's memory ([`WINDOW_MAPPED_MOST`]) its
    /// snapshot read them over the bus, write-combined:
    /// under 1 MB a frame took the snapshots from 2.3 ms (a run that had no
    /// such ranges) to 26-120 ms, 62% of the submitting thread (a run's
    /// profile: `copy_jobs` in `take_snapshots`, the loads of the copy).
    pub(crate) fn closing(&self, address: usize, len: usize) {
        if self.owned {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        if pending.contains(&range) {
            return;
        }
        pending.push(range);
        pending.closed.insert(range);
        self.has_pending.store(true, Ordering::Release);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.owned {
            return;
        }
        if self.mapped {
            MAPPED[3].fetch_add(1, Ordering::Relaxed);
        }
        let range = (address, address + len);
        let mut pending = locked(&self.pending, 2);
        #[cfg(feature = "diagnostics")]
        {
            SNAP_STATS[0].fetch_add(1, Ordering::Relaxed);
            SNAP_STATS[1].fetch_add(pending.len() as u64, Ordering::Relaxed);
        }
        // Counted for this submission (once), whether or not an earlier one
        // still holds the range (the copy-back runs on its own thread).
        {
            let mut flights = locked(&self.flights, 3);
            #[cfg(feature = "diagnostics")]
            SNAP_STATS[11].fetch_add(flights.0.len() as u64, Ordering::Relaxed);
            flights.declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times. A range
        // declared closed only (`closing`) has no snapshot yet: it gets one
        // now, as a range shaders write.
        if pending.contains(&range) {
            if !pending.closed(&range) || self.card.is_some() {
                return;
            }
            pending.closed.remove(&range);
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            self.has_pending.store(true, Ordering::Release);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            // (Most declared ranges lie elsewhere in the copy. A closed
            // range has no bytes in the snapshot.)
            if e <= address || a >= address + len || (a, e) == range || pending.closed(&(a, e)) {
                continue;
            }
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
            if parts.is_empty() {
                break;
            }
        }
        pending.push(range);
        self.has_pending.store(true, Ordering::Release);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        if self.mapped {
            mapped_read(0, taken);
        }
        let total = self.len as usize;
        let mut before = locked(&self.before, 4);
        #[cfg(feature = "diagnostics")]
        let made = std::time::Instant::now();
        let snapshot = before.get_or_insert_with(|| {
            #[cfg(feature = "diagnostics")]
            SNAP_STATS[6].fetch_add(1, Ordering::Relaxed);
            pooled(total)
        });
        #[cfg(feature = "diagnostics")]
        SNAP_STATS[7].fetch_add(made.elapsed().as_micros() as u64, Ordering::Relaxed);
        if taken == 0 {
            return;
        }
        let at = snapshot.as_mut_ptr() as usize;
        // Noted, and taken with the submission's other snapshots when its
        // refreshes are done (`take_snapshots`): the range is declared from
        // here on, so nothing changes its bytes before then. The snapshot's
        // memory stays where it is until the range is done with
        // (`copy_back_done`).
        #[cfg(feature = "diagnostics")]
        SNAP_STATS[10].fetch_add(taken as u64, Ordering::Relaxed);
        let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
        let data = self.data as usize;
        snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, at + from, to - from)));
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). So not the
    /// title's bytes either, as they were read a moment before: only the
    /// runs of bytes the GPU changed are stored ([`merge_piece`],
    /// [`store_runs`]). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`]. `found` is the pieces of the range that
    /// differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Vec<(usize, usize)>) -> usize {
        let _zone = larp_tracy::zone!("what shaders wrote: copy back");
        // (Memory the GPU owns has no declared ranges to put back.)
        if self.owned {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: title memory read only where the GPU wrote.
            let differing = found;
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // The pieces' guards opened together.
            self.opening(differing.iter().copied());
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut runs) = (Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some(first) = back_piece(host, old, &mut title, &mut runs, read) else {
                    continue;
                };
                // Only the runs the GPU changed ([`merge_piece`]). The last
                // landing of the range: a run not stored stays in the copy
                // alone, as where title memory is not there to read.
                written += store_runs(start + at + first, &title, &runs, &mut Vec::new());
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// The relay: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// The relay, for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, those
    /// bytes only ([`merge_piece`]), and the stretch from the first to the
    /// last of them into the snapshot, so that the next flight's merge
    /// finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || self.owned || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            let (id, start) = (self.id, self.start as usize);
            race(4, || format!("copy {id}: merge of {:#x}+{n:#x} found no snapshot", start + at));
            return 0;
        };
        if self.mapped {
            mapped_read(3, n);
        }
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            let id = self.id;
            race(5, || format!("copy {id}: merge of {:#x}+{n:#x} left, title memory not there", start + at));
            return 0;
        }
        let mut runs = Vec::new();
        merge_piece(now, held, title, 0, &mut runs);
        // The snapshot takes the card's bytes only where they reached title
        // memory ([`take_stored`]), as it does not where it could not be read.
        let mut failed = Vec::new();
        let stored = store_runs(start + at, title, &runs, &mut failed);
        take_stored(held, now, 0, &failed);
        stored
    }

    /// After [`Shadow::copy_back_with`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// Several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
        if !free.is_empty() {
            if free.len() <= 4 {
                pending.retain(|r| !free.contains(r));
            } else {
                let free: std::collections::HashSet<(usize, usize)> = free.into_iter().collect();
                pending.retain(|r| !free.contains(r));
            }
        }
        if !pending.is_empty() {
            return;
        }
        self.has_pending.store(false, Ordering::Release);
        if self.card.is_some() {
            return;
        }
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bytes) = before.take() {
            drop(before);
            // Parts noted for the snapshot and not yet taken: none, if
            // nothing declared is released early (the lock order is
            // `pending`, `before`, `SNAPS`, as in `writing`).
            {
                let (lo, hi) = (bytes.as_ptr() as usize, bytes.as_ptr() as usize + bytes.capacity());
                let snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
                let noted = snaps.iter().filter(|&&(_, to, _)| to >= lo && to < hi).count();
                if noted > 0 {
                    let (id, start) = (self.id, self.start);
                    race(2, || format!("copy {id} at {start:#x}: snapshot given back with {noted} parts noted, {} ranges released now", ranges.len()));
                }
            }
            give_back(bytes);
        }
    }

    /// Whether `range` (address, end) is among the ranges shaders may be
    /// writing ([`Shadow::writing`], [`Shadow::closing`]) not yet done.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds(&self, range: (usize, usize)) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).contains(&range)
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire) && !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind, and why: a range shaders may be writing holds a
    /// page the title wrote since the copy last took it. The answer comes
    /// from the write-watch journal alone, as the submission's one asking
    /// left it (`crate::watch::asked_any`); where the journal cannot say it is
    /// yes. A page the copy never took whole counts as written if the title
    /// ever wrote it. Why: 0 the memory
    /// is not write-watched, 1 the submission's asking did not cover the
    /// range (view memory that is guarded and not write-watched), 2 the
    /// journal has a page there that the title wrote since the copy took
    /// it (whole 64 KiB pages: the title may have written other bytes of
    /// the page than the declared ones).
    pub(crate) fn stale_why(&self, address: usize, len: usize) -> Option<usize> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to || !self.has_pending.load(Ordering::Acquire) {
            return None;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return None;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return Some(0);
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().find_map(|(a, e)| match crate::watch::asked_any(a, e, |page, write| {
            page >= base && copied.get(page - base).is_none_or(|&at| at == 0 || write > at)
        }) {
            Some(true) => Some(2),
            Some(false) => None,
            None => Some(1),
        })
    }

    /// Where [`Shadow::stale_why`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        // Memory the GPU owns: the title's bytes are never put in.
        if from >= to || self.owned || !self.has_pending.load(Ordering::Acquire) {
            return false;
        }
        // Not the closed ranges ([`Shadow::closing`]): a card copy of a
        // flight writes them over whatever is put in now, and the step
        // that reads them is itself done on the card behind it.
        let busy: Vec<(usize, usize)> = {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            pending
                .iter()
                .filter(|&&(a, e)| a < to && e > from && !pending.closed(&(a, e)))
                .map(|&(a, e)| (a.max(from), e.min(to)))
                .collect()
        };
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            MERGE_SETTLES[0].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let base = start / PAGE;
        let mut title = vec![0u8; PAGE];
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of one run's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, stale)) = WATCH_SCRATCH.with(|cell| {
                let mut written = cell.borrow_mut();
                let now = crate::watch::writes_into(a, e, &mut written)?;
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                let stale: Vec<usize> = written
                    .iter()
                    .filter(|&&(page, write)| page >= base && copied.get(page - base).is_none_or(|&at| at == 0 || write > at))
                    .map(|&(page, _)| page)
                    .collect();
                Some((now, stale))
            }) else {
                MERGE_SETTLES[1].fetch_add(1, Ordering::Relaxed);
                return true;
            };
            for page in stale {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                let title = &mut title[..n];
                // The lock of the copy's reference (the snapshot, or the
                // CPU's side of a copy in the card's memory), from before
                // title memory is read until the title's bytes are in: with
                // the copy-back on its own thread (the module's notes) that thread
                // puts what the card wrote into title memory and into the
                // reference under the same lock, and a page read before
                // such a merge and compared after it would take the card's
                // bytes for the title's.
                let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                // A page that is not there is left as it is, and looked at
                // again next time.
                if !crate::host::read_into(lo as *const u8, title) {
                    continue;
                }
                MERGED[0].fetch_add(1, Ordering::Relaxed);
                let at = lo - start;
                if self.card.is_some() {
                    // SAFETY: inside the mapping of the copy's CPU side,
                    // which only the submitting thread writes.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                    let runs = changed_runs(title, held);
                    if runs.len() > *runs_left {
                        MERGE_SETTLES[3].fetch_add(1, Ordering::Relaxed);
                        return true;
                    }
                    *runs_left -= runs.len();
                    for (r, m) in runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        self.card_changed(at + r, at + r + m);
                        MERGED[1].fetch_add(1, Ordering::Relaxed);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                } else {
                    let Some(snapshot) = before.as_mut() else {
                        MERGE_SETTLES[2].fetch_add(1, Ordering::Relaxed);
                        return true;
                    };
                    // SAFETY: the snapshot's allocation holds the copy's
                    // bytes at the copy's offsets (`writing`), and these
                    // are in a declared range.
                    let held = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
                    for (r, m) in changed_runs(title, held) {
                        // SAFETY: inside the copy's mapping. The card may be
                        // writing the copy beside these bytes; they are
                        // written here and nothing around them.
                        unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        MERGED[1].fetch_add(1, Ordering::Relaxed);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                }
                drop(before);
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
        }
        false
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        let _zone = larp_tracy::zone_fine!("mirror: bring a range up to date");
        // Memory the GPU owns: the copy holds its bytes.
        if self.owned {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy: Vec<(usize, usize)> = if self.has_pending.load(Ordering::Acquire) {
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .filter(|&(a, e)| a < to && e > from)
                .collect()
        } else {
            Vec::new()
        };
        // Diagnostics: the bytes left alone under shader writes
        // (`crate::askwhy`).
        #[cfg(feature = "diagnostics")]
        if !busy.is_empty() && crate::askwhy::on() {
            let left: usize = outside(from, to, busy.clone()).iter().map(|r| r.1 - r.0).sum();
            crate::askwhy::busy(to - from - left);
        }
        // Diagnostics: the write-combined heap's bytes asked about, by
        // class (`crate::wcheap`).
        #[cfg(feature = "diagnostics")]
        if crate::regions::meets_wc_heap(from, to - from) {
            crate::wcheap::refresh(&self.held, &outside(from, to, busy.clone()));
        }
        // Final ranges there (`crate::finals`): taken once per generation,
        // never asked about; the rest as below.
        if crate::finals::touches(from, to) {
            if let Some(bytes) = self.update_final(&outside(from, to, busy.clone())) {
                return bytes;
            }
        }
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let mut gaps = Vec::new();
            let mut at = from;
            for (a, e) in busy {
                if a > at {
                    gaps.push((at, a));
                }
                at = at.max(e);
            }
            if at < to {
                gaps.push((at, to));
            }
            #[cfg(feature = "diagnostics")]
            {
                GAPS[0].fetch_add(1, Ordering::Relaxed);
                GAPS[1].fetch_add(gaps.len() as u64, Ordering::Relaxed);
            }
            return gaps.into_iter().map(|(a, e)| self.update_free(a, e)).sum();
        }
        self.update_free(from, to)
    }

    /// [`Shadow::update`] of `gaps` (in order, apart; where no shader
    /// writes) when final ranges lie there (`crate::finals::refresh`):
    /// their parts the copy does not hold at their generation are copied,
    /// the others left alone with nothing asked, and the rest of each gap
    /// is brought up to date as
    /// [`Shadow::update_free`] does ([`Shadow::update_pieces`]). `None`
    /// (nothing done) if no final range meets a gap.
    fn update_final(&self, gaps: &[(usize, usize)]) -> Option<usize> {
        let mut any = false;
        let mut bytes = 0;
        // The parts outside final ranges, each with its gap.
        let mut pieces: Vec<(usize, usize, (usize, usize))> = Vec::new();
        for &(from, to) in gaps {
            let once = |a: usize, b: usize| {
                #[cfg(feature = "diagnostics")]
                crate::regions::why(a, b, crate::regions::Why::Final);
                self.copy(a, b)
            };
            match crate::finals::refresh(&self.held, from, to, crate::finals::Path::Refresh, once) {
                Some((plain, copied)) => {
                    any = true;
                    bytes += copied;
                    pieces.extend(plain.into_iter().map(|(a, b)| (a, b, (from, to))));
                }
                None => pieces.push((from, to, (from, to))),
            }
        }
        if !any {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            let all: usize = gaps.iter().map(|g| g.1 - g.0).sum();
            let plain: usize = pieces.iter().map(|p| p.1 - p.0).sum();
            crate::askwhy::finals(all - plain);
        }
        Some(bytes + self.update_pieces(&pieces))
    }

    /// Brings `pieces` (in order, apart; each with the gap of
    /// [`Shadow::update`] it lies in) up to date as [`Shadow::update_free`]
    /// does, where the rest of their gaps is final ranges just brought up
    /// to date. The pieces of a gap whose pages meet are one asking of the
    /// write watch or the guards; a final range that covers a whole page
    /// between two pieces splits them, and its pages are not asked about. A
    /// page is noted copied if its gap holds all of it that is in the copy:
    /// the bytes of it outside the pieces are final and in the copy.
    fn update_pieces(&self, pieces: &[(usize, usize, (usize, usize))]) -> usize {
        let mut bytes = 0;
        let mut i = 0;
        while i < pieces.len() {
            let span = pieces[i].2;
            let mut k = i + 1;
            while k < pieces.len() && pieces[k].2 == span && pieces[k].0 / PAGE <= (pieces[k - 1].1 - 1) / PAGE + 1 {
                k += 1;
            }
            let group: Vec<(usize, usize)> = pieces[i..k].iter().map(|&(a, b, _)| (a, b)).collect();
            i = k;
            let (first, last) = (group[0].0, group[group.len() - 1].1);
            if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
                #[cfg(feature = "diagnostics")]
                let asking = std::time::Instant::now();
                if let Some((now, written)) = crate::watch::writes_marked(first, last, true, None) {
                    if self.watched.load(Ordering::Relaxed) == 0 {
                        let _ = self.watched.compare_exchange(
                            0,
                            1,
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                        );
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::watch::observe(first, last);
                        let us = asking.elapsed().as_micros() as u64;
                        crate::regions::asked(first, us);
                        crate::askwhy::asked(first, last, us);
                    }
                    let subs = if written.is_empty() {
                        Vec::new()
                    } else {
                        crate::watch::subpages(first, last)
                    };
                    let copied = self.copy_stale_pieces(&group, span, now, &written, &subs);
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        let asked: usize = group.iter().map(|r| r.1 - r.0).sum();
                        add(C::Checked, asked as u64);
                        add(C::Unchanged, asked.saturating_sub(copied) as u64);
                    }
                    bytes += copied;
                    continue;
                }
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
            }
            // Not watched (or nothing asked): copied whole.
            bytes += group.iter().map(|&(a, b)| self.update_free(a, b)).sum::<usize>();
        }
        bytes
    }

    /// [`Shadow::copy_stale`] of the pieces of one asking (in order, apart,
    /// in the gap `span`): which pages are stale is decided for all of
    /// them before any page is noted, so a page two pieces share is copied
    /// in both; a page is noted copied at `now` if `span` holds all of it
    /// that is in the copy, or only contiguous dirty 4 KiB sub-pages when
    /// `subs` applies.
    fn copy_stale_pieces(
        &self,
        pieces: &[(usize, usize)],
        span: (usize, usize),
        now: u64,
        written: &[(usize, u64)],
        subs: &[(usize, u64, u64, u16)],
    ) -> usize {
        let (runs, why) = {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            plan_stale_piece_spans(
                self.start as usize,
                self.len as usize,
                &mut copied,
                pieces,
                span,
                now,
                written,
                subs,
            )
        };
        #[cfg(feature = "diagnostics")]
        for (x, y, never) in why {
            crate::regions::why(
                x,
                y,
                if never { crate::regions::Why::First } else { crate::regions::Why::Written },
            );
            crate::askwhy::said(y - x);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = why;
        let mut bytes = 0;
        for (a, b) in runs {
            bytes += self.copy(a, b);
        }
        bytes
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        let mode = self.watched.load(Ordering::Relaxed);
        if mode != NOT_WATCHED {
            let cached = {
                let spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                spans.get(&(from, to)).copied()
            };
            if let Some((is_guarded, last_asked, prev_ep)) = cached {
                let still_clean = if is_guarded && mode == WATCHED_GUARDED {
                    crate::watch::clean_guarded_or_journal(from, to, last_asked, Some(prev_ep))
                } else if !is_guarded && mode == 1 {
                    crate::watch::clean_ahead_or_journal(from, to, last_asked, Some(prev_ep))
                } else {
                    None
                };
                if let Some(new_ep) = still_clean {
                    if new_ep != prev_ep {
                        let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                        spans.insert((from, to), (is_guarded, last_asked, new_ep));
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        let n = (to - from) as u64;
                        add(C::Checked, n);
                        add(C::Unchanged, n);
                    }
                    return 0;
                }
            }

            let skip = cold_skip();
            let mut marks = Vec::new();
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();

            // Known guarded view spans go straight to guards without touching GetWriteWatch.
            if mode == WATCHED_GUARDED {
                if let Some((now, written)) =
                    crate::watch::writes_guarded_marked(from, to, skip.then_some(&mut marks))
                {
                    #[cfg(feature = "diagnostics")]
                    {
                        let us = asking.elapsed().as_micros() as u64;
                        crate::regions::asked(from, us);
                        crate::askwhy::asked(from, to, us);
                    }
                    let copied =
                        self.copy_stale(from, to, now, &written, &[], skip.then_some(marks.as_slice()));
                    if let Some(ep) = crate::watch::clean_guarded_or_journal(from, to, now, None) {
                        let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                        if spans.len() >= 8192 {
                            spans.clear();
                        }
                        spans.insert((from, to), (true, now, ep));
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        add(C::Checked, (to - from) as u64);
                        add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                    }
                    return copied;
                }
                marks.clear();
            }

            if let Some((now, written)) =
                crate::watch::writes_marked(from, to, false, skip.then_some(&mut marks))
            {
                self.watched.store(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    crate::watch::observe(from, to);
                    let us = asking.elapsed().as_micros() as u64;
                    crate::regions::asked(from, us);
                    crate::askwhy::asked(from, to, us);
                }
                let subs = if written.is_empty() {
                    Vec::new()
                } else {
                    crate::watch::subpages(from, to)
                };
                let copied = self.copy_stale(
                    from,
                    to,
                    now,
                    &written,
                    &subs,
                    skip.then_some(marks.as_slice()),
                );
                if let Some(ep) = crate::watch::clean_ahead_or_journal(from, to, now, None) {
                    let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                    if spans.len() >= 8192 {
                        spans.clear();
                    }
                    spans.insert((from, to), (false, now, ep));
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }

            marks.clear();
            if let Some((now, written)) =
                crate::watch::writes_guarded_marked(from, to, skip.then_some(&mut marks))
            {
                self.watched.store(WATCHED_GUARDED, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    let us = asking.elapsed().as_micros() as u64;
                    crate::regions::asked(from, us);
                    crate::askwhy::asked(from, to, us);
                }
                let copied =
                    self.copy_stale(from, to, now, &written, &[], skip.then_some(marks.as_slice()));
                if let Some(ep) = crate::watch::clean_guarded_or_journal(from, to, now, None) {
                    let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                    if spans.len() >= 8192 {
                        spans.clear();
                    }
                    spans.insert((from, to), (true, now, ep));
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        crate::askwhy::whole(to - from);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::regions::why(from, to, crate::regions::Why::Unwatched);
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer, or only contiguous dirty 4 KiB
    /// runs from `subs` (`LARP_DIRTY_4K`) while skipping unchanged 2 MiB chunks
    /// via `marks` (`LARP_COLD_SKIP`).
    fn copy_stale(
        &self,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
        subs: &[(usize, u64, u64, u16)],
        marks: Option<&[(usize, u64)]>,
    ) -> usize {
        let plan = {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            let mut verified = marks
                .is_some()
                .then(|| self.verified.lock().unwrap_or_else(|e| e.into_inner()));
            plan_stale_spans(
                self.start as usize,
                self.len as usize,
                &mut copied,
                verified.as_deref_mut(),
                from,
                to,
                now,
                written,
                subs,
                marks,
            )
        };
        #[cfg(feature = "diagnostics")]
        for (x, y, first_copy) in plan.why {
            crate::regions::why(
                x,
                y,
                if first_copy { crate::regions::Why::First } else { crate::regions::Why::Written },
            );
            crate::askwhy::said(y - x);
        }
        let mut bytes = 0;
        for (a, b) in plan.runs {
            bytes += self.copy(a, b);
        }
        if marks.is_some() {
            COLD_SKIP[0].fetch_add(plan.walked as u64, Ordering::Relaxed);
            COLD_SKIP[1].fetch_add(plan.passed as u64, Ordering::Relaxed);
        }
        bytes
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy —
    /// never the sub-ranges a taken buffer holds (issue #266): the title no
    /// longer keeps the GPU's bytes there, so copying them would put stale
    /// bytes over the copy (and `card_changed` would then send them up).
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        // Fast path: no taken buffer in the way (lock-free in the common case).
        if !crate::regions::touches_taken(from, to - from) {
            return self.copy_range(from, to);
        }
        let mut bytes = 0;
        let mut piece = from;
        for (taken_from, taken_to) in crate::regions::taken_ranges(from, to - from) {
            if piece < taken_from {
                bytes += self.copy_range(piece, taken_from.min(to));
            }
            piece = piece.max(taken_to);
            if piece >= to {
                break;
            }
        }
        if piece < to {
            bytes += self.copy_range(piece, to);
        }
        bytes
    }

    /// Copies title memory `[from, to)` into the copy: the caller cut it to
    /// the buffer and away from taken buffers.
    fn copy_range(&self, from: usize, to: usize) -> usize {
        let start = self.start as usize;
        #[cfg(feature = "diagnostics")]
        crate::regions::read(from, to);
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// At submission, the ranges of title memory a submission's lists read
    /// through views of the engine's size (`crate::rootsize`), in any
    /// order: each is copied whole ([`Shadow::take_exact`]) but where
    /// shaders of a submission not yet copied back may be writing (those
    /// parts are left as [`Shadow::update`] leaves them), and where final
    /// ranges the copy holds lie (`crate::finals`).
    /// Returns the ranges after joining, the bytes copied and the bytes
    /// left alone under shader writes.
    pub(crate) fn take_exact(&self, ranges: &[(usize, usize)]) -> (usize, usize, usize) {
        if self.owned {
            return (0, 0, 0);
        }
        let ranges = self.cut(ranges);
        let (Some(&(from, _)), Some(&(_, to))) = (ranges.first(), ranges.last()) else {
            return (0, 0, 0);
        };
        let count = ranges.len();
        let asked: usize = ranges.iter().map(|r| r.1 - r.0).sum();
        let busy = self.busy(from, to);
        let free = if busy.is_empty() { ranges } else { outside_ranges(&ranges, busy) };
        let mut copied = 0;
        for &(lo, hi) in &free {
            // Final ranges there (`crate::finals`): taken once per
            // generation, then left alone.
            let once = |a: usize, b: usize| {
                crate::regions::why(a, b, crate::regions::Why::Final);
                self.copy(a, b)
            };
            let plain = match crate::finals::refresh(&self.held, lo, hi, crate::finals::Path::BySize, once) {
                Some((plain, bytes)) => {
                    copied += bytes;
                    plain
                }
                None => vec![(lo, hi)],
            };
            for (a, b) in plain {
                crate::regions::why(a, b, crate::regions::Why::BySize);
                copied += self.copy(a, b);
            }
        }
        let free_bytes: usize = free.iter().map(|r| r.1 - r.0).sum();
        (count, copied, asked - free_bytes)
    }

    /// `ranges` of title memory cut to the buffer, in order, those that
    /// overlap or touch as one.
    fn cut(&self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        joined(ranges.iter().map(|&(a, b)| (a.max(start), b.min(end))).filter(|r| r.0 < r.1).collect())
    }

    /// The ranges shaders of a submission not yet copied back may be
    /// writing, cut to title memory `[from, to)`: what a refresh leaves
    /// alone, as [`Shadow::update`] does.
    fn busy(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        if !self.has_pending.load(Ordering::Acquire) {
            return Vec::new();
        }
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect()
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        mark_card_dirty(&card.dirty, &card.has_dirty, &CARD_ANY_DIRTY, from, to);
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((&card.staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// Before a copy-back puts `pieces` (offset in the copy, bytes) into
    /// title memory: their guards opened together
    /// (`crate::watch::opening`).
    pub(crate) fn opening(&self, pieces: impl Iterator<Item = (usize, usize)>) {
        let start = self.start as usize;
        crate::watch::opening(pieces.map(|(at, n)| (start + at, n)));
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, those bytes only, as
    /// [`Shadow::copy_back_with`] puts them; the CPU's side takes the
    /// stretch from the first to the last of them merged (the title's
    /// bytes as read between them) and sends it up before the next
    /// submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // As in `copy_back_with`: the card's byte where it is not what
            // it was before the submission, else the title's as read; the
            // CPU's side takes that, and only the card's runs are stored.
            let mut runs = Vec::new();
            merge_piece(gpu, old, title, 0, &mut runs);
            old.copy_from_slice(title);
            // The last landing: a run not stored stays in the copy alone.
            written = store_runs(start + at, title, &runs, &mut Vec::new());
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// The relay, for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, those bytes
    /// only ([`merge_piece`]), and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            dirty
                .iter()
                .copied()
                .chain(sent.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)))
                .filter(|&(a, b)| a < at + n && b > at)
                .collect()
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let mut runs = Vec::new();
        let parts = outside(at, at + n, skip);
        for &(a, b) in &parts {
            let (a, b) = (a - at, b - at);
            merge_piece(&gpu[a..b], &held[a..b], &mut title[a..b], a, &mut runs);
        }
        if !mapped {
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            for &(a, b) in &parts {
                held[a - at..b - at].copy_from_slice(&gpu[a - at..b - at]);
            }
            if !runs.is_empty() {
                let id = self.id;
                race(5, || format!("copy {id} (card): merge of {:#x}+{n:#x} into its CPU side only, title memory not there", start + at));
            }
            return 0;
        }
        // The CPU's side takes the card's bytes only where they reached
        // title memory ([`take_stored`]).
        let mut failed = Vec::new();
        let stored = store_runs(start + at, title, &runs, &mut failed);
        for &(a, b) in &parts {
            let (a, b) = (a - at, b - at);
            take_stored(&mut held[a..b], &gpu[a..b], a, &failed);
        }
        stored
    }
}

/// Diagnostics. Nothing here changes a copy or counts as a use of it.
#[cfg(feature = "diagnostics")]
impl Shadow {
    /// Where shaders find the copy: "card" (a card side), "mapped" (the
    /// card's memory the CPU maps), "fed" (the graphics heap fed in the
    /// card's memory),
    /// "pcw" and "pcb" (a window, a title buffer's copy, in the PC's
    /// memory).
    pub(crate) fn placement(&self) -> &'static str {
        if self.pieces {
            "pieces"
        } else if self.uploaded.is_some() {
            "uploaded"
        } else if self.fed {
            "fed"
        } else if self.owned {
            "owned"
        } else if self.card.is_some() {
            "card"
        } else if self.mapped {
            "mapped"
        } else if self.window {
            "pcw"
        } else {
            "pcb"
        }
    }
}

struct Entry<S = Arc<Shadow>> {
    end: u64,
    shadow: Option<S>,
    /// A buffer of the write-combined heap the GPU owns (`crate::wcheap`):
    /// its copy is made in the card's memory, never from title memory.
    taken: bool,
    /// Of such a buffer: title memory holds bytes the CPU wrote (initial
    /// data, a write lock closed) that go up to the copy once it is made.
    upload: bool,
    /// A buffer object of `crate::bufobj`, in its class or not: while in
    /// the class its copy is [`Shadow::uploaded_copy`], made at its first
    /// use; once it has left the class, a mirrored copy.
    object: Option<Arc<crate::bufobj::Object>>,
}

/// Title buffers by (start address, resource), with their copy once made.
/// Read by every lookup ([`find`]) of every recording thread; written where
/// an entry is registered, removed or reclassed, or its copy is made or let
/// go.
static BUFFERS: RwLock<BTreeMap<(u64, usize), Entry>> = RwLock::new(BTreeMap::new());

type Buffers = BTreeMap<(u64, usize), Entry>;

fn buffers() -> std::sync::RwLockReadGuard<'static, Buffers> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

fn buffers_mut() -> std::sync::RwLockWriteGuard<'static, Buffers> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // Under the lock, before anything changes: an answer a thread kept
    // ([`Kept`]) is given no more.
    OPENED.fetch_add(1, Ordering::Release);
    map
}

/// How often the table of title buffers was opened for a change
/// ([`buffers_mut`]).
static OPENED: AtomicU64 = AtomicU64::new(0);

/// An answer of [`lookup`] a thread keeps: while the table is as it was
/// (`opened`), every ask `[address, end)` with `from <= address < until` and
/// `end <= self.end` finds the same buffer, whose copy is `copy`, the fed
/// heap's.
///
/// The answer holds the copy (`copy`, counted on this thread alone): an ask
/// it answers takes a count of the thread's and writes nothing another
/// thread reads ([`Found`]). A copy the table has let go stays with the
/// thread until its next ask no answer meets ([`found`]): at most [`KEPT`]
/// copies, with a thread that asks no more.
///
/// Why the span answers alike ([`holding_span`]): the buffer that holds an
/// ask is the first, going down from the ask's address among the buffers
/// that start at or below it, that ends at or past the ask's end. From
/// `from` to `until` the buffers that start at or below the address are the
/// same ones in the same order, and those passed over before the holder end
/// at or below `from`, so they hold no ask that begins there.
struct Kept {
    opened: u64,
    from: u64,
    until: u64,
    end: u64,
    copy: std::rc::Rc<Arc<Shadow>>,
}

/// A copy [`found`] gives. One a thread's kept answer gives ([`Kept`]) is
/// counted on that thread alone: taking it and letting it go write nothing
/// the other recording threads read, where a count on the copy itself is
/// one line of memory all of them write at every view made and every
/// address looked up. [`Found::shared`] takes the copy's own count, for
/// what outlives the ask or leaves the thread.
pub(crate) enum Found {
    Kept(std::rc::Rc<Arc<Shadow>>),
    Shared(Arc<Shadow>),
}

impl std::ops::Deref for Found {
    type Target = Arc<Shadow>;

    fn deref(&self) -> &Arc<Shadow> {
        match self {
            Found::Kept(copy) => copy,
            Found::Shared(copy) => copy,
        }
    }
}

impl Found {
    /// The copy, counted on itself.
    pub(crate) fn shared(self) -> Arc<Shadow> {
        match self {
            Found::Kept(copy) => Arc::clone(&copy),
            Found::Shared(copy) => copy,
        }
    }
}

/// Answers a thread keeps at a time.
const KEPT: usize = 16;

thread_local! {
    /// The thread's kept answers and the place of the next one.
    static KEPT_ANSWERS: std::cell::RefCell<(Vec<Kept>, usize)> = const { std::cell::RefCell::new((Vec::new(), 0)) };
}

/// Asks for the fed heap answered by a kept answer, and by the table
/// (diagnostics builds).
#[cfg(feature = "diagnostics")]
static KEPT_ASKS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// [`OPENED`] at the last report.
#[cfg(feature = "diagnostics")]
static OPENED_SEEN: AtomicU64 = AtomicU64::new(0);

/// The diagnostics report's line of [`KEPT_ASKS`] and [`LOST`].
#[cfg(feature = "diagnostics")]
pub(crate) fn kept_report(frames: f64) {
    let n = |k: usize| KEPT_ASKS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    let opened = OPENED.load(Ordering::Relaxed);
    tracing::debug!(
        "the fed heap's copy found by address per frame: {:.0} by an answer the thread kept, {:.0} by the table \
         of title buffers; the table opened for a change {:.1} times a frame; copies made and let go, another \
         thread's stored first or the buffer changed, {:.2} a frame",
        n(0),
        n(1),
        opened.abs_diff(OPENED_SEEN.swap(opened, Ordering::Relaxed)) as f64 / frames,
        LOST.swap(0, Ordering::Relaxed) as f64 / frames
    );
}

/// `f` of the copy a kept answer of the calling thread gives for `[address,
/// end)`, if one does. Checks slot 0 first so the hottest answer hits in O(1).
#[inline]
fn kept<R>(address: u64, end: u64, f: impl FnOnce(&std::rc::Rc<Arc<Shadow>>) -> R) -> Option<R> {
    let opened = OPENED.load(Ordering::Acquire);
    KEPT_ANSWERS.with_borrow(|(kept, _)| {
        kept.iter()
            .find(|k| k.opened == opened && k.from <= address && address < k.until && end <= k.end)
            .map(|k| f(&k.copy))
    })
}

/// Same as [`kept`], returning the full valid span `(from, until, end)` alongside the copy.
#[inline]
fn kept_with_span(address: u64, end: u64) -> Option<(Arc<Shadow>, u64, u64, u64)> {
    let opened = OPENED.load(Ordering::Acquire);
    KEPT_ANSWERS.with_borrow(|(kept, _)| {
        kept.iter()
            .find(|k| k.opened == opened && k.from <= address && address < k.until && end <= k.end)
            .map(|k| (Arc::clone(&k.copy), k.from, k.until, k.end))
    })
}

/// The calling thread keeps `answer`, and lets go the answers the table's
/// change has ended, with their copies; with none ended and no place free,
/// in the place of the oldest.
fn keep(answer: Kept) {
    KEPT_ANSWERS.with_borrow_mut(|(kept, next)| {
        kept.retain(|k| k.opened == answer.opened);
        if kept.len() < KEPT {
            kept.push(answer);
        } else {
            *next %= KEPT;
            kept[*next] = answer;
            *next = (*next + 1) % KEPT;
        }
    });
}

/// How the layer registers a title buffer (`crate::wcheap::registering`).
pub(crate) enum Registered {
    /// Mirrored, as any title memory.
    Mirrored,
    /// A buffer of the write-combined heap the GPU owns (`crate::wcheap`):
    /// with whether it has bytes the CPU wrote (initial data).
    Taken(bool),
    /// A buffer object of `crate::bufobj`.
    Uploaded(Arc<crate::bufobj::Object>),
}

/// A title buffer exists at `start` (`len` bytes). Inside the title's
/// creation of a buffer the write-combined heap gives to the GPU
/// (`crate::wcheap::registering`), it is taken here, before anything can
/// ask for its copy: a copy of another title buffer still registered over
/// its bytes (the buffer that had the address before, kept past its
/// release) is let go first, and windows outside buffers already over it
/// are counted (`crate::regions::Refused::WindowBefore`). Inside the
/// creation of a buffer object of `crate::bufobj` this registration is the
/// object's, and other title buffers still registered over its bytes are
/// let go the same way.
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let class = crate::wcheap::registering(start as usize, len as usize);
    insert(resource, start, len, class);
}

/// The buffer object `object` (`crate::bufobj`), which no resource of the
/// API registered inside its creation, at the creation's return: with
/// count x stride, under no resource (key 0).
pub(crate) fn register_object(object: Arc<crate::bufobj::Object>) {
    let (start, len) = (object.start as u64, object.len as u64);
    insert(0, start, len, Registered::Uploaded(object));
}

/// Whether a registered title buffer shares a byte with `[start, start +
/// len)`.
pub(crate) fn meets_registered(start: usize, len: usize) -> bool {
    let (start, end) = (start as u64, (start + len.max(1)) as u64);
    buffers().range(..(end, 0)).rev().take(256).any(|(_, e)| e.end > start)
}

fn insert(resource: usize, start: u64, len: u64, class: Registered) {
    let end = start + len;
    let take = match class {
        Registered::Taken(data) => Some(data),
        _ => None,
    };
    let uploaded = matches!(class, Registered::Uploaded(_));
    let mut stale: Vec<Arc<Shadow>> = Vec::new();
    // The end of an entry this one replaces under the same key, if longer:
    // its range is told changed too.
    let mut told = end;
    {
        let mut map = buffers_mut();
        // Another buffer registered over a buffer object in its class: its
        // entry is not the object's (counted, must be 0).
        if !uploaded
            && crate::bufobj::any()
            && map
                .range(..(end, 0))
                .rev()
                .take(256)
                .any(|(_, e)| e.end > start && e.object.as_ref().is_some_and(|o| o.in_class()))
        {
            crate::bufobj::registered_over(start as usize, len as usize);
        }
        if take.is_some() || uploaded {
            let over: Vec<(u64, usize)> = map
                .range(..(end, 0))
                .rev()
                .take(256)
                .filter(|(k, e)| e.end > start && (k.1 != resource || uploaded))
                .map(|(k, _)| *k)
                .collect();
            for key in over {
                let gone = map.remove(&key);
                if let Some(entry) = &gone {
                    crate::descriptor::stage::changed(key.0, entry.end);
                }
                let gone = gone.and_then(|e| e.shadow);
                if take.is_some() {
                    crate::wcheap::stale_entry(gone.is_some());
                }
                stale.extend(gone);
            }
        }
        let (taken, upload, object) = match class {
            Registered::Mirrored => (false, false, None),
            Registered::Taken(data) => (true, data, None),
            Registered::Uploaded(object) => (false, false, Some(object)),
        };
        insert_entry(
            &mut map,
            (start, resource),
            Entry { end, shadow: None, taken, upload, object },
            &mut told,
            &mut stale,
        );
        // The buffer answers for its range from now on (and the one it
        // replaced no more for its own). Told under the lock, as every
        // other change is: no find sees the new map with the old count.
        crate::descriptor::stage::changed(start, told);
    }
    for shadow in stale {
        crate::host::retire(shadow);
    }
    if take.is_some() {
        let (windows, any_removable) = {
            let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
            let mut count = 0usize;
            let mut removable = false;
            for (_, s) in overlapping_windows(&loose, start, end, &LONGEST_WINDOW) {
                count += 1;
                removable |= s.window && !s.owned;
            }
            (count, removable)
        };
        for _ in 0..windows {
            crate::regions::refused(crate::regions::Refused::WindowBefore, start as usize, len as usize);
        }
        // Loose title mirrors over the new taken buffer would keep serving
        // (and refreshing) stale title bytes: retire the map's non-owned
        // windows over it so later asks make clipped windows instead
        // (issue #266). Held copies age out through `let_go_idle`.
        // `regions::take` already ran before this `LOOSE.read()` scan, and
        // `loose_window` rechecks `regions::touches_taken` under `LOOSE.write()`,
        // so when the read scan sees no removable window none can be published
        // over `[start, end)` afterward.
        if any_removable {
            let gone: Vec<Arc<Shadow>> = {
                let mut loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
                let over: Vec<(u64, u64)> = overlapping_windows(&loose, start, end, &LONGEST_WINDOW)
                    .filter(|(_, s)| s.window && !s.owned)
                    .map(|(k, _)| *k)
                    .collect();
                over.into_iter().filter_map(|key| loose.remove(&key)).collect()
            };
            for shadow in gone {
                let (wstart, wlen) = shadow.span();
                crate::descriptor::stage::changed(wstart, wstart + wlen);
                crate::host::retire(shadow);
            }
        }
    }
}

/// The buffer object `object` (`crate::bufobj`) is released, or another
/// creation took its memory: its entries go, however they were registered,
/// with their copies, which the lists and uploads that hold them keep
/// alive.
pub(crate) fn let_go_object(object: &Arc<crate::bufobj::Object>) {
    let start = object.start as u64;
    let gone: Vec<Arc<Shadow>> = {
        let mut map = buffers_mut();
        let keys: Vec<(u64, usize)> = map
            .range((start, 0)..=(start, usize::MAX))
            .filter(|(_, e)| e.object.as_ref().is_some_and(|o| Arc::ptr_eq(o, object)))
            .map(|(k, _)| *k)
            .collect();
        keys.into_iter()
            .filter_map(|k| map.remove(&k))
            .filter_map(|e| {
                crate::descriptor::stage::changed(start, e.end);
                e.shadow
            })
            .collect()
    };
    for shadow in gone {
        crate::host::retire(shadow);
    }
}

/// A write lock on the buffer object `object` (`crate::bufobj`) closed:
/// the whole object goes up from title memory to its copy, ordered before
/// the next submission ([`owned_sends`]); before its first use nothing
/// does (that use reads title memory).
pub(crate) fn object_written(object: &Arc<crate::bufobj::Object>) -> crate::bufobj::Closed {
    let start = object.start as u64;
    let shadow = {
        let map = buffers();
        map.range((start, 0)..=(start, usize::MAX))
            .find(|(_, e)| e.object.as_ref().is_some_and(|o| Arc::ptr_eq(o, object)))
            .and_then(|(_, e)| e.shadow.clone())
            .filter(|s| s.uploaded.is_some())
    };
    match shadow {
        Some(shadow) => {
            owned_upload(&shadow, Upload::Written);
            crate::bufobj::Closed::Sent
        }
        None => crate::bufobj::Closed::BeforeUse,
    }
}

/// The taken buffer at `start` (`crate::wcheap`) closed a write lock: the
/// whole buffer goes up from title memory to its copy, ordered before the
/// next submission ([`owned_sends`]), or when the copy is made if it is not
/// yet. Some(true) if it went up now, Some(false) if it waits for the copy,
/// None if no taken buffer is registered there.
pub(crate) fn taken_written(start: u64) -> Option<bool> {
    // Its copy made, as at most closes: found with the table left as it is.
    let made = buffers()
        .range((start, 0)..=(start, usize::MAX))
        .map(|(_, e)| e)
        .find(|e| e.taken)
        .and_then(|e| e.shadow.clone().filter(|s| s.taken));
    if let Some(shadow) = made {
        owned_upload(&shadow, Upload::Written);
        return Some(true);
    }
    let shadow = {
        let mut map = buffers_mut();
        let entry = map.range_mut((start, 0)..=(start, usize::MAX)).map(|(_, e)| e).find(|e| e.taken)?;
        match &entry.shadow {
            Some(shadow) if shadow.taken => shadow.clone(),
            _ => {
                entry.upload = true;
                return Some(false);
            }
        }
    };
    owned_upload(&shadow, Upload::Written);
    Some(true)
}

/// The readback object at `start` (`crate::copyback`) holds a CPU write
/// found at a lock's close: the whole object goes up from title memory to
/// its copy ahead of the next submission, or when the copy is made if it is
/// not yet. True if it went up now.
pub(crate) fn readback_written(start: u64) -> bool {
    // Already materialized in the common case: avoid taking `BUFFERS.write()`
    // and bumping `OPENED` (matching `taken_written`).
    let made = buffers()
        .range((start, 0)..=(start, usize::MAX))
        .map(|(_, e)| e)
        .find(|e| e.taken)
        .and_then(|e| e.shadow.clone().filter(|s| s.readback.is_some()));
    if let Some(shadow) = made {
        owned_upload(&shadow, Upload::Readback);
        return true;
    }
    let shadow = {
        let mut map = buffers_mut();
        let Some(entry) = map.range_mut((start, 0)..=(start, usize::MAX)).map(|(_, e)| e).find(|e| e.taken) else {
            return false;
        };
        match &entry.shadow {
            Some(shadow) if shadow.readback.is_some() => shadow.clone(),
            _ => {
                entry.upload = true;
                return false;
            }
        }
    };
    owned_upload(&shadow, Upload::Readback);
    true
}

/// The taken buffer at `start` is released (`crate::wcheap`): out of the
/// table with its copy, which the lists that hold it keep alive. Returns
/// whether one was there.
pub(crate) fn let_go_taken(start: u64) -> bool {
    let gone: Vec<Option<Arc<Shadow>>> = {
        let mut map = buffers_mut();
        let keys: Vec<(u64, usize)> =
            map.range((start, 0)..=(start, usize::MAX)).filter(|(_, e)| e.taken).map(|(k, _)| *k).collect();
        keys.into_iter()
            .filter_map(|k| map.remove(&k))
            .map(|e| {
                crate::descriptor::stage::changed(start, e.end);
                e.shadow
            })
            .collect()
    };
    let any = !gone.is_empty();
    for shadow in gone.into_iter().flatten() {
        crate::host::retire(shadow);
    }
    any
}

/// Why a taken buffer's or a buffer object's bytes go up from title
/// memory.
#[derive(Clone, Copy)]
pub(crate) enum Upload {
    /// Its initial data, or a write lock closed before its copy was made
    /// (a buffer object: its first use).
    First,
    /// A write lock closed.
    Written,
    /// A readback object's CPU write, found at a lock's close
    /// (`crate::copyback`, which counts it).
    Readback,
}

/// An upload of title memory to a copy in the card's memory, waiting for
/// the next submission ([`owned_sends`]): the caller copies `len` bytes
/// from `offset` in `upload` to the start of `copy` ahead of the
/// submission's lists.
pub(crate) struct OwnedSend {
    pub(crate) copy: Arc<Shadow>,
    pub(crate) upload: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) len: u64,
    /// The upload arena it was cut from (`crate::staging::Piece`); none for
    /// a buffer of its own, which the caller retires once it is on the queue.
    arena: Option<usize>,
}

impl OwnedSend {
    /// Whether `upload` is a buffer of its own (retired by the caller).
    pub(crate) fn own_buffer(&self) -> bool {
        self.arena.is_none()
    }
}

/// The uploads waiting, and the upload memory they are cut from.
struct Sends {
    sends: Vec<OwnedSend>,
    staging: crate::staging::Staging,
}

static OWNED_SENDS: Mutex<Sends> = Mutex::new(Sends {
    sends: Vec::new(),
    staging: crate::staging::Staging::new("upload memory of buffer objects and taken buffers", crate::bufobj::upload_memory),
});

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match OWNED_SENDS.try_lock() {
        Ok(mut sends) => sends.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "buffer objects: released idle upload arenas");
    }
}
/// Whether [`OWNED_SENDS`] may hold any (asked at every submission).
static OWNED_WAITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Uploads of taken buffers' bytes since the start, by [`Upload`]: count
/// and bytes each, then those that found no upload buffer.
pub(crate) static OWNED_UPLOADS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`OWNED_SENDS`] taken for a copy's first upload ([`Upload::First`]) by
/// [`lookup`], with the piece of upload memory cut for it: under the table's
/// write lock, before the copy is stored in the table and before that lock
/// is let go. The caller stores the copy, lets the table go and queues the
/// upload ([`owned_upload_held`]). Another thread finds the copy only once
/// the table is let go, so its next submission ([`owned_sends`]) waits for
/// this lock and takes the upload, and a close's upload of the copy
/// ([`object_written`], [`taken_written`], [`readback_written`]) queues
/// behind it, with later bytes. A submission asks first whether any upload
/// waits ([`owned_sends_waiting`]): told so here, before the table is let
/// go.
///
/// The piece is cut here, before anything is stored: `Err` where upload
/// memory must be made first. The caller then stores nothing, lets both
/// locks go, makes it ([`crate::staging::Want::make`]) and tries the store
/// again with it (`made`), so that the copy is never in the table while its
/// first upload is not queued and [`OWNED_SENDS`] is free. What of `made`
/// is not used stays in it, for the caller to drop with no lock held.
///
/// First-use reservations (here and in `objdirect::begin`) nest the two
/// locks in this order. Nothing done under
/// [`OWNED_SENDS`] takes the table's lock, waits for a thread that holds
/// it, or makes memory on the host: the cut from upload memory made
/// already, the store of the copy with what goes with it (the buffer
/// object's first use, the readback's note of its copy, the staged views'
/// change: locks of their own, under which nothing else is taken), the
/// read of title memory (it does not wait for a change of the mapping,
/// `crate::safecopy::read`), and the counts' and checks' own locks. Its
/// cost: the table's write lock, which every recording thread's
/// find waits for, is held while this waits for an upload under way on
/// another thread (a cut and a read of title memory), at a copy's first use
/// only; this copy's own bytes are read with the table let go.
fn first_sends(
    len: u64,
    made: &mut Option<crate::staging::Made>,
) -> Result<(std::sync::MutexGuard<'static, Sends>, crate::staging::Piece), crate::staging::Want> {
    let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    let piece = sends.staging.cut_from(len, made)?;
    OWNED_WAITING.store(true, Ordering::Release);
    Ok((sends, piece))
}

/// The bytes of title memory under the copy `shadow` (a taken buffer's, a
/// buffer object's), now, into upload memory that goes to the copy on the
/// card ahead of the next submission's lists ([`owned_sends`];
/// `Host::small_send`). The piece is cut, the bytes read and the upload
/// queued in one section of [`OWNED_SENDS`]: a later upload holds later
/// bytes, whichever threads make them. Upload memory is made with the lock
/// let go (`crate::staging`): the submitting thread waits for this lock.
fn owned_upload(shadow: &Arc<Shadow>, why: Upload) {
    // `LARP_OBJECT_DIRECT`: a close's bytes written in place where the marks
    // allow it (falls through to the queued upload otherwise).
    if matches!(why, Upload::Written)
        && shadow.object_direct.is_some()
        && let Some(write) = objdirect::begin(shadow, crate::bufobj::Sent::Close)
    {
        write.finish();
        return;
    }
    let mut made: Option<crate::staging::Made> = None;
    loop {
        let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
        match sends.staging.cut_from(shadow.len, &mut made) {
            Ok(piece) => {
                owned_upload_held(sends, piece, shadow, why);
                // (Made for another length: dropped unlocked.)
                drop(made);
                return;
            }
            Err(want) => {
                drop(sends);
                drop(made.take());
                match want.make_for_close() {
                    Some(m) => made = Some(m),
                    None => {
                        no_upload(shadow);
                        return;
                    }
                }
            }
        }
    }
}

/// No upload memory could be made for the copy `shadow`'s upload: its bytes
/// did not go up (counted; said once).
fn no_upload(shadow: &Shadow) {
    if shadow.uploaded.is_some() {
        crate::bufobj::no_upload();
    } else if OWNED_UPLOADS[4].fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{:#x}", shadow.start),
            len = shadow.len,
            "taken buffer: its bytes could not go up to its copy, no upload buffer"
        );
    }
}

/// Both staging and direct mappings are write-combined. Read only from
/// title memory, including when recording diagnostics.
fn write_object(object: &crate::bufobj::Object, why: crate::bufobj::Sent, into: &mut [u8]) {
    debug_assert_eq!(object.len, into.len());
    // Diagnostics builds' check hashes what goes up: read beside,
    // not from the upload memory (write-combined).
    #[cfg(feature = "diagnostics")]
    {
        let mut beside = vec![0u8; into.len()];
        if !crate::host::read_title(object.start as *const u8, &mut beside) {
            beside.fill(0);
        }
        into.copy_from_slice(&beside);
        crate::bufobj::sent(object, why, &beside);
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        if !crate::host::read_title(object.start as *const u8, into) {
            into.fill(0);
        }
        crate::bufobj::sent(object, why, into);
    }
}

/// [`owned_upload`] with [`OWNED_SENDS`] held already (`sends`) and the
/// piece of upload memory cut in that same section (`piece`, of
/// `shadow.len` bytes at least).
fn owned_upload_held(
    mut sends: std::sync::MutexGuard<'static, Sends>,
    piece: crate::staging::Piece,
    shadow: &Arc<Shadow>,
    why: Upload,
) {
    let len = shadow.len;
    let crate::staging::Piece { buffer: upload, offset, data, arena } = piece;
    // SAFETY: the upload memory's mapping, `len` bytes at least.
    let into = unsafe { std::slice::from_raw_parts_mut(data, len as usize) };
    match &shadow.uploaded {
        Some(object) => {
            let why = match why {
                Upload::First => crate::bufobj::Sent::First,
                Upload::Written | Upload::Readback => crate::bufobj::Sent::Close,
            };
            // A post-cut fallback can race a reserved first write. Wait for
            // its stores to drain before taking a later snapshot.
            let _writing = shadow.object_direct.as_deref().map(objdirect::Direct::lock);
            write_object(object, why, into);
        }
        None => {
            // A readback object: what goes up is what the layer left on the
            // card, hashed beside (the upload memory is write-combined).
            if let Some(rb) = &shadow.readback {
                let mut beside = vec![0u8; len as usize];
                if !crate::host::read_title(shadow.start as *const u8, &mut beside) {
                    beside.fill(0);
                }
                into.copy_from_slice(&beside);
                crate::copyback::readbacks::sent_up(rb, &beside);
            } else if !crate::host::read_title(shadow.start as *const u8, into) {
                // A page not readable reads as zeros.
                into.fill(0);
            }
            if !matches!(why, Upload::Readback) {
                let i = why as usize * 2;
                OWNED_UPLOADS[i].fetch_add(1, Ordering::Relaxed);
                OWNED_UPLOADS[i + 1].fetch_add(len, Ordering::Relaxed);
            }
        }
    }
    sends.sends.push(OwnedSend { copy: shadow.clone(), upload, offset, len, arena });
    objdirect::queued(shadow);
    OWNED_WAITING.store(true, Ordering::Release);
}

/// Whether uploads of taken buffers or buffer objects wait for a
/// submission ([`owned_sends`]).
pub(crate) fn owned_sends_waiting() -> bool {
    OWNED_WAITING.load(Ordering::Acquire)
}

/// The uploads waiting, in the order they were made, taken by submission
/// `number`: the caller copies each ahead of the submission's lists and
/// retires the upload buffers of their own once they are on the queue. The
/// arenas they were cut from are used again once that submission has
/// finished.
pub(crate) fn owned_sends(number: u64) -> Vec<OwnedSend> {
    let mut s = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    OWNED_WAITING.store(false, Ordering::Release);
    let sends = std::mem::take(&mut s.sends);
    for send in &sends {
        s.staging.taken(send.arena, number);
        objdirect::taken(&send.copy, number);
    }
    sends
}

/// `heapfeed::cut`'s second epoch bump for object-direct writes: under
/// `OWNED_SENDS`, so a write entering its epoch under the same lock
/// (`objdirect::begin`) is either counted in an epoch the cut waits for
/// or enters the next one (decided after the cut, hence covered by the
/// post-cut gate). `heapfeed::cut` calls this after its own cut.
pub(crate) fn cut_objdirect_epoch() -> u64 {
    let _sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    crate::heapfeed::bump_direct_epoch()
}

fn insert_entry<S>(
    map: &mut BTreeMap<(u64, usize), Entry<S>>,
    key: (u64, usize),
    entry: Entry<S>,
    told: &mut u64,
    stale: &mut Vec<S>,
) {
    if let Some(old) = map.insert(key, entry) {
        *told = (*told).max(old.end);
        stale.extend(old.shadow);
    }
}

fn unregister_from<'a, S: 'a>(
    lock: impl FnOnce() -> std::sync::RwLockWriteGuard<'a, BTreeMap<(u64, usize), Entry<S>>>,
    resource: usize,
    start: u64,
    on_change: impl FnOnce(u64, u64),
    retire: impl FnOnce(S),
) {
    let gone = {
        let mut map = lock();
        // Another buffer or a window answers for its range from now on (told
        // under the lock).
        map.remove(&(start, resource)).and_then(|entry| {
            on_change(start, entry.end);
            entry.shadow
        })
    };
    if let Some(shadow) = gone {
        retire(shadow);
    }
}

/// The title released it; lists that still hold its copy keep it alive, and
/// any copy still stored in the table is retired outside `BUFFERS.write()` (larp #5470).
pub(crate) fn unregister(resource: usize, start: u64) {
    unregister_from(
        buffers_mut,
        resource,
        start,
        crate::descriptor::stage::changed,
        crate::host::retire,
    );
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
#[track_caller]
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    found(address, len).map(Found::shared)
}

/// A registered buffer couldn't get its card allocation or initial upload.
/// A later lookup can retry. Callers that would cache a null
/// view or defer a read past the source's lifetime must distinguish this
/// from a range with no host copy.
#[derive(Clone, Copy, Debug)]
pub(crate) struct UploadUnavailable;

#[track_caller]
pub(crate) fn try_find(address: u64, len: u64) -> Result<Option<Arc<Shadow>>, UploadUnavailable> {
    Ok(try_found(address, len)?.map(Found::shared))
}

/// Like [`find`], also returning the valid address span `(from, until, end)`
/// over which the same registered non-object buffer answers any query
/// `[a, a + l)` with `from <= a < until` and `a + l <= end` until `stage::seq()`
/// changes (`buffers_mut()`). Used by `draw::Memo`'s range-based MRU cache so
/// consecutive indirect draws / vertex / index / CBV reads at different offsets
/// inside the same buffer avoid repeating `BUFFERS.read()` + `BTreeMap` walks.
#[track_caller]
pub(crate) fn try_find_with_span(
    address: u64,
    len: u64,
) -> Result<Option<(Arc<Shadow>, u64, u64, u64)>, UploadUnavailable> {
    let Some(end) = address.checked_add(len.max(1)) else { return Ok(None) };
    if crate::pieces::holds(address, len) {
        return Ok(crate::pieces::answer(address)
            .map(|s| (s, address, address.saturating_add(1), end)));
    }
    #[cfg(feature = "diagnostics")]
    if crate::pager::in_arena(address as usize, 1) {
        crate::pieces::arena_asked(address, std::panic::Location::caller());
    }
    if let Some(hit) = kept_with_span(address, end) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        return Ok(Some(hit));
    }
    // Fast read-lock lookup returning the full valid span when already materialized.
    {
        let map = buffers();
        if let Some((_, entry, from)) = holding_entry(&map, address, end) {
            if let Some(shadow) = &entry.shadow {
                if entry.object.is_none() {
                    let until = next_start_above(&map, address);
                    if shadow.fed {
                        #[cfg(feature = "diagnostics")]
                        KEPT_ASKS[1].fetch_add(1, Ordering::Relaxed);
                        keep(Kept {
                            opened: OPENED.load(Ordering::Acquire),
                            from,
                            until,
                            end: entry.end,
                            copy: std::rc::Rc::new(shadow.clone()),
                        });
                    }
                    note_small(shadow);
                    return Ok(Some((shadow.clone(), from, until, entry.end)));
                }
                if let Some(object) = &entry.object && object.in_class() {
                    return Ok(Some((shadow.clone(), address, address.saturating_add(1), end)));
                }
            }
        }
    }
    // Cold path: materialize shadow or resolve loose window (exact-only span).
    let opened = OPENED.load(Ordering::Acquire);
    KEPT_ANSWERS.with_borrow_mut(|(kept, _)| {
        if kept.iter().any(|k| k.opened != opened) {
            kept.retain(|k| k.opened == opened);
        }
    });
    Ok(lookup(address, len, end)?.map(|s| (s, address, address.saturating_add(1), end)))
}

/// [`find`], with the copy as the calling thread has it ([`Found`]): for an
/// ask that uses the copy and lets it go.
#[track_caller]
pub(crate) fn found(address: u64, len: u64) -> Option<Found> {
    try_found(address, len).ok().flatten()
}

/// Like [`found`], preserving a transient refusal of the first upload.
#[track_caller]
pub(crate) fn try_found(address: u64, len: u64) -> Result<Option<Found>, UploadUnavailable> {
    let Some(end) = address.checked_add(len.max(1)) else { return Ok(None) };
    // A piece's address (`crate::pieces`): its buffer's host copy object.
    if crate::pieces::holds(address, len) {
        return Ok(crate::pieces::answer(address).map(Found::Shared));
    }
    // An address of the streaming allocator's arena reaching the card with
    // no piece: answered as any title memory, and counted with its asker.
    #[cfg(feature = "diagnostics")]
    if crate::pager::in_arena(address as usize, 1) {
        crate::pieces::arena_asked(address, std::panic::Location::caller());
    }
    // The fed heap, asked about by the thread before, the table as it was
    // then: the same copy, with no lock taken.
    if let Some(copy) = kept(address, end, std::rc::Rc::clone) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        return Ok(Some(Found::Kept(copy)));
    }
    // Not answered: the answers the table's change has ended go, with
    // their copies, whatever this ask finds.
    let opened = OPENED.load(Ordering::Acquire);
    KEPT_ANSWERS.with_borrow_mut(|(kept, _)| {
        if kept.iter().any(|k| k.opened != opened) {
            kept.retain(|k| k.opened == opened);
        }
    });
    Ok(lookup(address, len, end)?.map(Found::Shared))
}

/// The first 64 KiB of the address space: never mapped on Windows (nor
/// under Wine), and no title memory on the console.
///
/// An ask for title memory there outside any buffer gets no copy, nor an
/// ask outside buffers whose window would begin there (`loose`): the caller
/// then does what it does for memory with no copy (a view is left null, a
/// vertex buffer unbound, an indexed draw dropped), and a root constant
/// buffer or shader resource view there is bound to a buffer of zeros
/// (`crate::draw`, [`zeros`]): what a null view reads. Such an ask would
/// otherwise make the 4 MiB window at 0, whose bytes are whatever the host
/// has from 0x10000 on (on Wine a thread's stack, read through its guard
/// page).
///
/// One run: the window at 0 refreshed 0.4-3.1 times a frame, each time all
/// 4 MiB from 0 (1.6-13 MB a frame, 1-45 ms): only a root shader
/// resource view brings a copy up to date from its address to the copy's
/// end (`crate::draw`'s `root_view`), so that is a root view at address 0.
/// The asks the diagnostics named were at 0 (lengths 0, 1, 32, 80, 96 and
/// 480), at 2 (480) and at 7 (48).
const NULL_PAGE: u64 = 0x1_0000;

/// Asks for a copy of memory in the first 64 KiB outside any buffer since
/// the start.
pub(crate) static NULL_ASKS: AtomicU64 = AtomicU64::new(0);

/// Whether `address` lies in the first 64 KiB, where nothing is mapped.
pub(crate) fn in_null_page(address: u64) -> bool {
    address < NULL_PAGE
}

/// A buffer of zeros of 64 KiB, made once, that nothing writes: what a
/// root view at a null address reads ([`NULL_PAGE`]). Its GPU address,
/// or `None` if it could not be made.
pub(crate) fn zeros() -> Option<u64> {
    static ZEROS: std::sync::OnceLock<Option<(ID3D12Resource, u64)>> = std::sync::OnceLock::new();
    ZEROS
        .get_or_init(|| {
            // A committed resource starts zeroed.
            let (buffer, _) = host()?.shared_buffer(crate::hostmem::Pool::Copies, NULL_PAGE)?;
            crate::host::name(&buffer, || "zeros for views at a null address".into());
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some((buffer, gpu))
        })
        .as_ref()
        .map(|z| z.1)
}

/// Diagnostics: asks in the first 64 KiB outside any buffer, by where in
/// our code they were made (`std::panic::Location` of the caller of
/// `find`; s1's backtraces had no symbols): the first of each
/// place said with its address and length, then every power of two.
#[cfg(feature = "diagnostics")]
fn say_null_ask(address: u64, len: u64, at: &'static std::panic::Location<'static>) {
    static SAID: Mutex<Vec<(&'static std::panic::Location<'static>, u64)>> = Mutex::new(Vec::new());
    let times = {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        match said.iter_mut().find(|s| s.0 == at) {
            Some(s) => {
                s.1 += 1;
                s.1
            }
            None => {
                said.push((at, 1));
                1
            }
        }
    };
    if !times.is_power_of_two() {
        return;
    }
    tracing::warn!(
        address = format_args!("{address:#x}"),
        len,
        times,
        asked_at = %at,
        "host copy: of title memory asked for in the first 64 KiB, or outside buffers where its window would begin there, \
         none is made"
    );
}

/// The innermost title buffer holding `[address, end)`: as [`lookup`]
/// finds it, among the 64 that start at or below `address`.
fn holding(map: &Buffers, address: u64, end: u64) -> Option<(u64, usize)> {
    map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).map(|(k, _)| *k)
}

/// The outermost registered title buffer of the graphics heap that holds
/// the buffer `key`, as `[start, end)`: the heap's own title buffer (the
/// title's resource over its transient pool, frame heaps and pools), inside
/// which every other buffer of the heap lies. `None` if `key` is not in the
/// graphics heap.
fn heap_buffer(map: &Buffers, key: (u64, usize)) -> Option<(u64, u64)> {
    let end = map.get(&key)?.end;
    if !crate::regions::in_graphics_heap(key.0 as usize, end as usize) {
        return None;
    }
    map.range(..=(key.0, usize::MAX))
        .filter(|(k, e)| e.end >= end && crate::regions::in_graphics_heap(k.0 as usize, e.end as usize))
        .map(|(k, e)| (k.0, e.end))
        .min_by_key(|&(start, end)| (start, std::cmp::Reverse(end)))
}

/// [`holding`], returning the entry reference and the lower bound of addresses
/// whose asks find the same holder (`from.max(passed)`), in one `BTreeMap`
/// traversal. Call [`next_start_above`] only when the upper `until` bound is
/// needed (`Kept` caching or `find_with_span`).
fn holding_entry<S>(
    map: &BTreeMap<(u64, usize), Entry<S>>,
    address: u64,
    end: u64,
) -> Option<((u64, usize), &Entry<S>, u64)> {
    let mut from = None;
    let mut passed = 0;
    for (k, e) in map.range(..=(address, usize::MAX)).rev().take(64) {
        let from = *from.get_or_insert(k.0);
        if e.end >= end {
            return Some((*k, e, from.max(passed)));
        }
        passed = passed.max(e.end);
    }
    None
}

/// Start address of the first registered buffer strictly above `address`, or
/// `u64::MAX` when none exists.
fn next_start_above<S>(map: &BTreeMap<(u64, usize), Entry<S>>, address: u64) -> u64 {
    map.range((std::ops::Bound::Excluded((address, usize::MAX)), std::ops::Bound::Unbounded))
        .next()
        .map_or(u64::MAX, |(k, _)| k.0)
}

#[cfg(test)]
fn holding_span<S>(
    map: &BTreeMap<(u64, usize), Entry<S>>,
    address: u64,
    end: u64,
) -> Option<((u64, usize), u64, u64)> {
    let (key, _, from) = holding_entry(map, address, end)?;
    Some((key, from, next_start_above(map, address)))
}

/// The bytes from `base` a buffer view described as `[base, base + width)`
/// is found by, the view's elements ending at `read_end`: `width`, or the
/// size of the buffer registered at `base` where the description pads it.
///
/// The title describes the placed views of its vertex and index buffers
/// with the buffer's count x stride rounded up to 16 B
/// (`desc_create_buffer_srv_r16_q` 0x1415E6C70, `desc_create_buffer_srv_raw_q`
/// 0x144EC5A70; `gbuf_create_resource` 0x14006DC20 sizes their API resource
/// so too), while their memory is count x stride, allocated on 16 B, and
/// such a buffer with no API resource is registered with count x stride
/// (`crate::bufobj`). The view's elements end inside count x stride; the 4
/// to 12 bytes past it are the allocation's alignment. Found by the padded
/// width, no registered buffer held the view and the lookup made a window
/// outside buffers over it. So when
/// no registered buffer holds `[base, base + width)`, `width` is the
/// longest buffer at `base` rounded up to 16 B and the view's elements end
/// inside that buffer, the view is that buffer's.
pub(crate) fn view_extent(base: u64, width: u64, read_end: u64) -> u64 {
    if width == 0 || !width.is_multiple_of(16) {
        return width;
    }
    let Some(end) = base.checked_add(width) else { return width };
    // (A kept answer: a registered buffer holds it.)
    if kept(base, end, |_| ()).is_some() {
        return width;
    }
    let map = buffers();
    if holding(&map, base, end).is_some() {
        return width;
    }
    let Some((_, entry)) = map.range((base, 0)..=(base, usize::MAX)).max_by_key(|(_, e)| e.end) else {
        return width;
    };
    let len = entry.end - base;
    let padded = len.next_multiple_of(16) == width;
    let inside = read_end <= entry.end;
    #[cfg(feature = "diagnostics")]
    {
        // Another buffer registered in the bytes the cut leaves out: they
        // would not be the allocation's alignment (must be 0).
        let tail_held = map.range((entry.end, 0)..(end, 0)).next().is_some();
        let chain = entry.object.as_ref().map(|o| o.chain());
        drop(map);
        padded::seen(base, len, width, padded, inside, tail_held, chain);
    }
    if padded && inside { len } else { width }
}

/// Diagnostics of [`view_extent`] and of the windows outside buffers in the
/// two heaps.
#[cfg(feature = "diagnostics")]
mod padded {
    use std::collections::{HashMap, HashSet};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::writers::DEPTH;

    /// Views found by their buffer cut to its size, by the bytes cut
    /// (1 to 15); left to the padded width: not the buffer rounded up to
    /// 16 B, the view's elements past the buffer's end; cut with another
    /// buffer registered in the bytes left out; windows outside buffers
    /// made for asks in the two heaps.
    const CUT: usize = 0;
    const NOT_PADDED: usize = 16;
    const READ_PAST: usize = 17;
    const TAIL_HELD: usize = 18;
    const WINDOWS: usize = 19;
    const N: usize = 20;
    static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    /// The counts at the last report.
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);

    /// Per creation chain of the buffer cut to (none: a buffer of the
    /// API's): views cut, distinct buffers, the most bytes cut.
    #[derive(Default)]
    struct Site {
        views: u64,
        buffers: u64,
        most: u64,
    }
    type Sites = HashMap<[u64; DEPTH], Site>;
    static SITES: Mutex<Option<Sites>> = Mutex::new(None);
    /// The buffers (start, bytes) cut to so far, at most [`BUFFERS_MOST`].
    static CUT_TO: Mutex<Option<HashSet<(u64, u64)>>> = Mutex::new(None);
    const BUFFERS_MOST: usize = 1 << 16;

    pub(super) fn seen(
        base: u64,
        len: u64,
        width: u64,
        padded: bool,
        inside: bool,
        tail_held: bool,
        chain: Option<[u64; DEPTH]>,
    ) {
        let add = |i: usize| COUNTS[i].fetch_add(1, Relaxed);
        if !padded {
            add(NOT_PADDED);
            return;
        }
        if !inside {
            add(READ_PAST);
            return;
        }
        let cut = width - len;
        add(CUT + cut as usize);
        if tail_held {
            add(TAIL_HELD);
        }
        let new = {
            let mut set = CUT_TO.lock().unwrap_or_else(|e| e.into_inner());
            let set = set.get_or_insert_with(HashSet::new);
            set.len() < BUFFERS_MOST && set.insert((base, len))
        };
        let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        let site = sites.get_or_insert_with(HashMap::new).entry(chain.unwrap_or([0; DEPTH])).or_default();
        site.views += 1;
        site.buffers += u64::from(new);
        site.most = site.most.max(cut);
    }

    /// A window outside buffers was made for an ask in the two heaps.
    pub(super) fn window_made() {
        COUNTS[WINDOWS].fetch_add(1, Relaxed);
    }

    pub(super) fn report(frames: f64) {
        let now: [u64; N] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
        let last = std::mem::replace(&mut *LAST.lock().unwrap_or_else(|e| e.into_inner()), now);
        let per = |i: usize| (now[i] - last[i]) as f64 / frames.max(1.0);
        let cut_now: u64 = now[CUT..CUT + 16].iter().sum();
        let cut_last: u64 = last[CUT..CUT + 16].iter().sum();
        let by_bytes: Vec<String> =
            (1..16).filter(|&b| now[CUT + b] > 0).map(|b| format!("{b} B {}", now[CUT + b])).collect();
        let sites: Vec<String> = {
            let sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
            let mut rows: Vec<(&[u64; DEPTH], &Site)> = sites.iter().flatten().collect();
            rows.sort_by_key(|r| std::cmp::Reverse(r.1.views));
            rows.iter()
                .take(12)
                .map(|(chain, s)| {
                    let by = if chain.iter().all(|&f| f == 0) {
                        "a buffer of the API's".to_owned()
                    } else {
                        crate::writers::chain_text(chain)
                    };
                    format!("{} views, {} buffers, up to {} B cut: {by}", s.views, s.buffers, s.most)
                })
                .collect()
        };
        let (alive, alive_bytes) = super::windows_in_heaps();
        tracing::debug!(
            "  buffer views whose description pads their buffer (the width rounded up to 16 B past it), per frame: \
             found by the buffer cut to its size {:.1} ({cut_now} since the start; by the bytes cut: {}); left to the \
             padded width: not the buffer's size rounded up to 16 B {:.1} ({} since the start), elements past the \
             buffer's end {:.1} ({} since the start); cut with another buffer registered in the bytes left out (must \
             be 0) {} since the start; by the creation of the buffer cut to, since the start: {}. Windows outside \
             buffers for asks in the two heaps: made {:.2} a frame ({} since the start), alive {alive} ({:.1} MB)",
            (cut_now - cut_last) as f64 / frames.max(1.0),
            if by_bytes.is_empty() { "none".to_owned() } else { by_bytes.join(", ") },
            per(NOT_PADDED),
            now[NOT_PADDED],
            per(READ_PAST),
            now[READ_PAST],
            now[TAIL_HELD],
            if sites.is_empty() { "none".to_owned() } else { sites.join("; ") },
            per(WINDOWS),
            now[WINDOWS],
            alive_bytes as f64 / 1e6,
        );
    }
}

/// Diagnostics: the frame line of [`view_extent`] and of the windows
/// outside buffers in the two heaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn padded_report(frames: f64) {
    padded::report(frames);
}

/// Diagnostics: the windows outside buffers alive whose lowest ask lies in
/// the two heaps, and their bytes.
#[cfg(feature = "diagnostics")]
fn windows_in_heaps() -> (u64, u64) {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    loose
        .values()
        .filter(|s| crate::bufobj::counts_miss(s.asked[0].load(Ordering::Relaxed) as usize))
        .fold((0, 0), |(n, bytes), s| (n + 1, bytes + s.len))
}

/// Small copies asked for this frame, by placement ([`SMALL`]).
fn note_small(shadow: &Shadow) {
    if !shadow.owned && !shadow.mapped && shadow.len.next_multiple_of(1 << 16) < CARD_LEAST {
        // Read first: most asks find it noted (a store each time made
        // every binding thread write the copy's line).
        let frame = crate::frame::current();
        if shadow.seen.load(Ordering::Relaxed) != frame && shadow.seen.swap(frame, Ordering::Relaxed) != frame {
            SMALL[if shadow.card.is_some() { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// How [`lookup`] makes a title buffer's copy: decided under the table's
/// read lock, made with no lock held.
enum Plan {
    /// A buffer object in its class (`crate::bufobj`): its copy
    /// ([`Shadow::uploaded_copy`]), to which title memory's bytes go up
    /// ahead of the next submission.
    Uploaded(Arc<crate::bufobj::Object>),
    /// Memory the GPU owns (`crate::regions::owned`): a copy in the card's
    /// memory and nothing else ([`Shadow::owned_copy`]).
    Owned,
    /// The title's graphics heap while it is fed (`crate::heapfeed`): the
    /// fed heap's copy, which the heap's title buffer `[.0, .1)` is made
    /// and filled as if it is not yet ([`fed_for`]).
    Fed(u64, u64),
    /// Any other title memory: a copy of its own ([`mirrored`]).
    Mirrored,
}

/// What [`lookup`] read of a table entry when it decided its [`Plan`]:
/// the copy made is stored only in an entry that is still so.
struct Seen {
    end: u64,
    taken: bool,
    object: Option<Arc<crate::bufobj::Object>>,
    in_class: bool,
}

impl Seen {
    fn of(entry: &Entry) -> Seen {
        Seen {
            end: entry.end,
            taken: entry.taken,
            object: entry.object.clone(),
            in_class: entry.object.as_ref().is_some_and(|o| o.in_class()),
        }
    }

    fn holds(&self, entry: &Entry) -> bool {
        entry.end == self.end
            && entry.taken == self.taken
            && match (&entry.object, &self.object) {
                (None, None) => true,
                (Some(now), Some(then)) => Arc::ptr_eq(now, then) && now.in_class() == self.in_class,
                _ => false,
            }
    }
}

/// Copies [`lookup`] made and let go because another thread stored one
/// first, or the entry changed meanwhile (diagnostics builds, for
/// [`kept_report`]).
#[cfg(feature = "diagnostics")]
static LOST: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(crate) mod first_upload_tests;

/// [`found`] by the table of title buffers.
///
/// The table's lock protects the table; the host's calls that make a copy
/// are made with no lock of the table held, since every recording thread's
/// find waits for its write lock. So an ask that finds no copy decides what
/// to make under the read lock ([`Plan`], [`Seen`]), makes it with no lock
/// held, and stores it under the write lock with the entry looked up again:
/// if the buffer that holds the ask, its end or its class changed
/// meanwhile, it starts over; if another thread stored a usable copy
/// first, that one is the answer. A copy made and not stored is dropped
/// with the table let go; no submission named it, so it is not retired.
/// What its making counted (the host's account of its memory, the copies
/// alive, the bytes of copies in the card's memory, the small copies) its
/// drop takes back (`impl Drop for Shadow`).
#[track_caller]
fn lookup(address: u64, len: u64, end: u64) -> Result<Option<Arc<Shadow>>, UploadUnavailable> {
    // Upload memory made for a copy's first upload ([`first_sends`]),
    // carried to the next try. Declared before the table's guards: what is
    // left of it is dropped after they are let go.
    let mut upload: Option<crate::staging::Made> = None;
    'ask: loop {
        // Most asks find the buffer's copy made and its class as it was:
        // under the read lock, which all recording threads share. Else what
        // to make is decided there.
        let (key, seen, plan) = {
            let map = buffers();
            let Some((key, entry, from)) = holding_entry(&map, address, end) else {
                return Ok(missed(map, address, end, len));
            };
            if let Some(shadow) = &entry.shadow {
                // The fed heap, which is no buffer object's: its copy stands
                // until the table is opened, and the thread keeps the answer
                // (under the read lock: the count is the table's as read).
                if entry.object.is_none() && shadow.fed {
                    let until = next_start_above(&map, address);
                    #[cfg(feature = "diagnostics")]
                    KEPT_ASKS[1].fetch_add(1, Ordering::Relaxed);
                    keep(Kept {
                        opened: OPENED.load(Ordering::Acquire),
                        from,
                        until,
                        end: entry.end,
                        copy: std::rc::Rc::new(shadow.clone()),
                    });
                }
                match &entry.object {
                    // A buffer object in its class: its copy as made.
                    Some(object) if object.in_class() => return Ok(Some(shadow.clone())),
                    // One that left its class: once its uploaded copy is
                    // replaced (below), the mirrored copy.
                    Some(_) if shadow.uploaded.is_some() => {}
                    _ => {
                        note_small(shadow);
                        return Ok(Some(shadow.clone()));
                    }
                }
            }
            let bytes = entry.end - key.0;
            let plan = match &entry.object {
                // A buffer object in its class: its copy is made at its first
                // use, and title memory's bytes go up to it ahead of the next
                // submission. Once it has left the class: its copy goes (the
                // lists and views holding it keep it) and another is made as
                // for any title buffer.
                Some(object) if object.in_class() => Plan::Uploaded(object.clone()),
                _ if crate::regions::owned(key.0 as usize, bytes as usize) => Plan::Owned,
                // The title's graphics heap, whatever the size: fed in the
                // card's memory, another title buffer inside it sharing its
                // copy. While the card buffer is not yet made, the heap's own
                // title buffer is what is fed, whichever buffer of the heap is
                // asked for first ([`heap_buffer`]).
                _ if crate::regions::in_graphics_heap(key.0 as usize, (key.0 + bytes) as usize)
                    && crate::heapfeed::feeding(key.0, bytes) =>
                {
                    let heap = if crate::heapfeed::on() && !crate::heapfeed::made() { heap_buffer(&map, key) } else { None };
                    let (from, to) = heap.unwrap_or((key.0, key.0 + bytes));
                    Plan::Fed(from, to)
                }
                _ => Plan::Mirrored,
            };
            (key, Seen::of(entry), plan)
        };
        let bytes = seen.end - key.0;
        // Made with no lock held.
        let needs_card = matches!(plan, Plan::Uploaded(_) | Plan::Owned);
        let candidate = match plan {
            Plan::Uploaded(object) => Shadow::uploaded_copy(object).map(Arc::new),
            Plan::Owned => Shadow::owned_copy(key.0, bytes, false).map(Arc::new),
            Plan::Fed(from, to) => fed_for(key.0, bytes, from, to)
                .or_else(|| mirrored(key.0, bytes, false).map(Arc::new)),
            Plan::Mirrored => mirrored(key.0, bytes, false).map(Arc::new),
        };
        if candidate.is_none() && !needs_card {
            return Ok(None);
        }
        // On allocation failure, recheck the entry once. Another thread
        // may have won, or a mapped write may now be possible.
        let mut no_memory = false;
        // Stored under the write lock, the entry found again.
        loop {
            let mut map = buffers_mut();
            let entry = match holding(&map, address, end) {
                Some(k) if k == key => map.get_mut(&key).filter(|e| seen.holds(e)),
                _ => None,
            };
            let Some(entry) = entry else {
                drop(map);
                if let Some(copy) = candidate {
                    lost(copy);
                }
                continue 'ask;
            };
            // An uploaded copy of a buffer object that left its class is
            // replaced; any other copy another thread stored is the answer.
            let stale = !seen.in_class && entry.shadow.as_ref().is_some_and(|s| s.uploaded.is_some());
            if !stale && let Some(shadow) = &entry.shadow {
                let shadow = shadow.clone();
                drop(map);
                if let Some(copy) = candidate {
                    lost(copy);
                }
                note_small(&shadow);
                return Ok(Some(shadow));
            }
            let copy = candidate.as_ref().ok_or(UploadUnavailable)?;
            // A taken buffer whose title memory holds bytes the CPU wrote
            // (read here: a close may have said so since the plan) and a
            // buffer object: their bytes go up once, ahead of the next
            // submission, reserved before another thread can find the copy.
            let first = copy.uploaded.is_some() || (entry.taken && entry.upload && copy.taken);
            // Reserve the first mapped write before publishing the copy.
            // A close will serialize on its own lock, and the submission
            // cut waits for the write even when there are no queued sends.
            let direct = if first && copy.object_direct.is_some() {
                objdirect::begin(copy, crate::bufobj::Sent::First)
            } else {
                None
            };
            let sends = if first && direct.is_none() {
                if no_memory {
                    // A published owned copy bypasses later refreshes. Keep
                    // the pending bytes and first-use state for the next ask.
                    drop(map);
                    no_upload(copy);
                    return Err(UploadUnavailable);
                }
                match first_sends(copy.len, &mut upload) {
                    Ok(sends) => Some(sends),
                    Err(want) => {
                        // Nothing stored: both locks let go while it is made.
                        drop(map);
                        drop(upload.take());
                        #[cfg(test)]
                        let made = first_upload_tests::make(want);
                        #[cfg(not(test))]
                        let made = want.make();
                        match made {
                            Some(made) => upload = Some(made),
                            None => no_memory = true,
                        }
                        continue;
                    }
                }
            } else {
                None
            };
            if let Some(object) = &copy.uploaded {
                object.first_use();
            }
            if let Some(rb) = &copy.readback {
                rb.copy_made(copy);
            }
            if first && copy.uploaded.is_none() {
                entry.upload = false;
            }
            let old = if stale { entry.shadow.take() } else { None };
            if old.is_some() {
                crate::descriptor::stage::changed(key.0, entry.end);
            }
            entry.shadow = Some(copy.clone());
            drop(map);
            match (direct, sends) {
                (Some(write), _) => write.finish(),
                (_, Some((sends, piece))) => owned_upload_held(sends, piece, copy, Upload::First),
                _ => {}
            }
            if let Some(old) = old {
                crate::host::retire(old);
            }
            if copy.card.is_some() {
                CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(copy));
            }
            crate::cardmem::placeline::note(copy);
            note_small(copy);
            return Ok(candidate);
        }
    }
}

/// A copy [`lookup`] made and did not store, let go with no lock of the
/// table held (counted, diagnostics builds). The fed heap's copy is not
/// lost: the feed holds it.
fn lost(copy: Arc<Shadow>) {
    #[cfg(feature = "diagnostics")]
    if !copy.fed {
        LOST.fetch_add(1, Ordering::Relaxed);
    }
    drop(copy);
}

/// The fed heap's copy for the title buffer `[start, start + len)` of the
/// graphics heap, made and filled if it is not yet (`crate::heapfeed`
/// [`fill`](crate::heapfeed::fill)) as the copy of the heap's title buffer
/// `[from, to)`. `None` where the heap is not fed, or the card buffer is
/// made and does not hold the buffer: the buffer then has a copy of its own.
///
/// Made with no lock of the table held, under a lock of its own: it is made
/// once a run, and two threads would each make a card buffer of the heap's
/// size and the upload memory of its first fill.
fn fed_for(start: u64, len: u64, from: u64, to: u64) -> Option<Arc<Shadow>> {
    static MAKING: Mutex<()> = Mutex::new(());
    let making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    if !crate::heapfeed::feeding(start, len) {
        return None;
    }
    if let Some(fed) = crate::heapfeed::holding(start, len) {
        return Some(fed);
    }
    if crate::heapfeed::made() {
        crate::heapfeed::beside(start, len);
        return None;
    }
    let mut fed = Shadow::fed_copy(from, to - from).map(Arc::new);
    if let Some(fed) = &mut fed
        && crate::heapfeed::fill(fed)
    {
        return Some(fed.clone());
    }
    let filled = crate::heapfeed::holding(start, len);
    if filled.is_none() {
        crate::heapfeed::refused(start, len, "its card buffer, or upload memory for its first fill, could not be made");
    }
    // What was made and not filled goes with the lock let go.
    drop(making);
    drop(fed);
    filled
}

/// A new mirror always needs its CPU side. A promotion already has a
/// usable mirror, so reserve its card side first or keep the old copy.
/// A RAM refusal never enters `card_for`, charges VRAM or marks a spill
/// for the per-frame mover to retry.
fn mirror_buffers<H, C>(
    card_only: bool,
    ram_ok: bool,
    make_host: impl FnOnce() -> Option<H>,
    make_card: impl FnOnce() -> Option<C>,
    undo_card_charge: impl FnOnce(),
) -> Option<(H, Option<C>)> {
    let try_card = || if ram_ok { make_card() } else { None };
    if !card_only {
        return Some((make_host()?, try_card()));
    }
    let card = try_card()?;
    let Some(host) = make_host() else {
        undo_card_charge();
        return None;
    };
    Some((host, Some(card)))
}

#[test]
fn host_ram_floor_keeps_required_buffers_and_skips_promotion_work() {
    let no_card = || -> Option<()> { panic!("attempted card allocation") };
    let no_undo = || panic!("no charge to undo");
    let first = mirror_buffers(false, false, || Some(42), no_card, no_undo);
    assert_eq!(first, Some((42, None)));
    let no_host = || -> Option<u32> { panic!("reallocated an existing host mirror") };
    assert_eq!(mirror_buffers(true, false, no_host, no_card, no_undo), None);
    assert_eq!(mirror_buffers(false, true, || None::<u32>, no_card, no_undo), None);
    assert_eq!(mirror_buffers(false, true, || Some(42), || Some(7), no_undo), Some((42, Some(7))));
}

#[test]
fn host_ram_floor_preserves_promotion_rollback_and_card_budget_fallback() {
    let mut rolled_back = false;
    let failed = mirror_buffers(true, true, || None::<u32>, || Some(7), || rolled_back = true);
    assert_eq!(failed, None);
    assert!(rolled_back);
    let spilled = mirror_buffers(false, true, || Some(42), || None::<u32>, || panic!("no charge"));
    assert_eq!(spilled, Some((42, None)));
}

/// A mirrored copy of the title buffer `[start, start + len)`: a buffer in
/// the PC's memory of its size on 64 KiB (views ending in the buffer's last
/// 256 bytes fit; shaders write some buffers, so not upload memory), and,
/// for a big one with `cards`, a buffer in the card's memory that shaders
/// see, the one in the PC's memory then the CPU's side ([`card_for`]).
fn mirrored(start: u64, len: u64, card_only: bool) -> Option<Shadow> {
    let size = len.next_multiple_of(1 << 16);
    let host = host()?;
    let mut spilled = false;
    let mut slab = None;
    let make_host = || {
        let placed = crate::ownedslab::shadow_buffer(size, true).and_then(|(buffer, place)| {
            let mut data = std::ptr::null_mut();
            // SAFETY: a fresh resource placed in the CPU-visible WRITE_BACK
            // pool. A failed mapping drops the resource and its slab charge.
            unsafe { buffer.Map(0, None, Some(&mut data)) }.ok()?;
            if data.is_null() {
                return None;
            }
            slab = Some(place);
            Some((buffer, data.cast::<u8>()))
        });
        placed.or_else(|| host.shared_buffer(crate::hostmem::Pool::Copies, size))
    };
    let ((buffer, data), on_card) = mirror_buffers(
        card_only,
        crate::host::shadow_ram_ok(),
        make_host,
        || card_for(size, &mut spilled),
        || {
            CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        },
    )?;
    crate::host::name(&buffer, || format!("title buffer {start:#x}+{len:#x}"));
    let (buffer, card) = match on_card {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title buffer {start:#x}+{len:#x} on the card"));
            tracing::debug!(start = format_args!("{start:#x}"), len, "host copy: a buffer's is in the card's memory");
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                has_dirty: AtomicBool::new(false),
                sent: Mutex::default(),
                has_sent: AtomicBool::new(false),
                size,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if len >= 16 << 20 {
        tracing::debug!(start = format_args!("{start:#x}"), len, "host copy: a large buffer's made");
    } else {
        tracing::trace!(start = format_args!("{start:#x}"), len, "host copy: a buffer's made");
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    // A small one in the PC's memory alone: counted alive until its drop.
    if card.is_none() && size < CARD_LEAST {
        SMALL[0].fetch_add(1, Ordering::Relaxed);
    }
    shadow.slab = slab;
    shadow.card = card;
    if spilled {
        shadow.place.spilled();
    }
    Some(shadow)
}

/// An ask that no registered title buffer holds (`map`, the table as the
/// lookup read it, is let go first): no copy in the first 64 KiB, else the
/// window outside buffers ([`loose`]).
#[track_caller]
fn missed<M: std::ops::Deref<Target = Buffers>>(map: M, address: u64, end: u64, len: u64) -> Option<Arc<Shadow>> {
    // The miss count (`crate::bufobj`): an ask in the two heaps that
    // finds no registered object, and whether it begins inside a
    // registered buffer and ends beyond it.
    #[cfg(feature = "diagnostics")]
    let crossing = crate::bufobj::counts_miss(address as usize).then(|| {
        map.range(..=(address, usize::MAX)).rev().take(64).any(|(k, e)| k.0 <= address && e.end > address)
    });
    drop(map);
    // An ask in the first 64 KiB, which nothing maps (one run: a window
    // at 0 refreshed 2.2 times a frame, 15 ms, reaching a thread's
    // stack at 0x10000; a refresh of 0x0+0x20).
    if address < NULL_PAGE {
        #[cfg(feature = "diagnostics")]
        say_null_ask(address, len, std::panic::Location::caller());
        NULL_ASKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(crossing) = crossing {
        use crate::bufobj::Miss;
        let what = if crossing { Miss::Crossing } else { Miss::Unknown };
        crate::bufobj::missed(address as usize, (end - address) as usize, std::panic::Location::caller(), what);
    }
    loose(address, end, len <= 1)
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied):
/// 803 windows held 3.3 GB in one run's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB; of one run's 3,236 MB of windows,
/// 1,988 MB were ever copied, and 513 of its 782 windows (2,052 MB) were
/// asked for without a length, a root view that reads from its address to
/// the window's end. Cut on a 256 KiB grid, windows of draws that
/// bound different ranges of the same memory each copied their range: 350
/// MB copied per frame against 120 MB, 7,087 write-watch askings against
/// 2,600, and 5,263 windows (4.5 GB) let go in two minutes against 393 in
/// a whole run.
const WINDOW: u64 = 4 << 20;

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// The mirror window `[start, start + len)` clipped to the taken-free
/// `[gap_lo, gap_hi)` around an ask of `[address, ask_end)`: `None` when no
/// faithful window covers the ask (issue #266: the title no longer keeps
/// the GPU's bytes in taken buffers, so mirroring them shows stale bytes).
fn clip_window_to_gap(
    start: u64,
    len: u64,
    address: u64,
    ask_end: u64,
    gap_lo: u64,
    gap_hi: u64,
) -> Option<(u64, u64)> {
    let clipped_start = start.max(gap_lo);
    let clipped_end = (start + len).min(gap_hi);
    (clipped_end > clipped_start && address >= clipped_start && ask_end <= clipped_end)
        .then(|| (clipped_start, clipped_end - clipped_start))
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = RwLock::new(BTreeMap::new());
// WINDOW is a grid size, not a maximum. Publication raises this high-water
// mark under LOOSE.write before readers can observe the new window.
static LONGEST_WINDOW: AtomicU64 = AtomicU64::new(WINDOW);

fn overlapping_windows<'a, T>(
    windows: &'a BTreeMap<(u64, u64), T>,
    start: u64,
    end: u64,
    longest: &AtomicU64,
) -> impl Iterator<Item = (&'a (u64, u64), &'a T)> {
    let from = start.saturating_sub(longest.load(Ordering::Relaxed));
    windows.range((from, 0)..(end, 0)).filter(move |(k, _)| k.0 + k.1 > start)
}

/// Serializes loose-window creation without holding `LOOSE.write()` across
/// D3D12 heap/resource allocation, so recording threads hitting existing
/// windows, `let_go_idle`, and taken-buffer registration never stall on
/// 4 MiB allocations. Lock order: `MAKING_LOOSE` -> `LOOSE`.
static MAKING_LOOSE: Mutex<()> = Mutex::new(());

/// Shared hits adapted from Jardiim's ka1qux/clancy-larp b51bd24.
/// Keep the usage update and the handout under the same guard as the lookup
/// for `let_go_idle`. Allocate outside `windows.write()`, then recheck `key()`
/// under `windows.write()` before publication so racing taken-buffer
/// registrations (#266) never publish an unclipped window. Return whether
/// this call made the copy.
fn loose_window<T>(
    windows: &RwLock<BTreeMap<(u64, u64), Arc<T>>>,
    making: &Mutex<()>,
    key: impl Fn() -> Option<(u64, u64)>,
    note: impl Fn(&T),
    mut make: impl FnMut(u64, u64) -> Option<Arc<T>>,
    valid: impl Fn(&T, u64, u64) -> bool,
    changed: impl FnOnce(u64, u64),
) -> Option<(Arc<T>, bool)> {
    {
        let map = windows.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = map.get(&key()?) {
            note(shadow);
            return Some((shadow.clone(), false));
        }
    }
    // Serialize misses so racing threads on the same new 4 MiB window do not
    // duplicate D3D12 allocations, while keeping `windows` unlocked during
    // `make(...)`.
    let _making = making.lock().unwrap_or_else(|e| e.into_inner());
    let mut want = {
        let map = windows.read().unwrap_or_else(|e| e.into_inner());
        let k = key()?;
        if let Some(shadow) = map.get(&k) {
            note(shadow);
            return Some((shadow.clone(), false));
        }
        k
    };
    loop {
        let shadow = make(want.0, want.1)?;
        // A taken buffer may have clipped or invalidated the window while
        // `make` ran unlocked (#266). Recompute `key()` under the write guard
        // before publishing; drop any discarded copy outside the write guard.
        let mut map = windows.write().unwrap_or_else(|e| e.into_inner());
        let Some(now) = key() else {
            drop(map);
            drop(shadow);
            return None;
        };
        if let Some(existing) = map.get(&now) {
            note(existing);
            let hit = existing.clone();
            drop(map);
            drop(shadow);
            return Some((hit, false));
        }
        // A take can cover the whole window during make and disappear
        // before we reacquire the lock. The bounds alone cannot detect it.
        if now == want && valid(&shadow, now.0, now.1) {
            note(&shadow);
            map.insert(now, shadow.clone());
            changed(now.0, now.0 + now.1);
            drop(map);
            return Some((shadow, true));
        }
        drop(map);
        drop(shadow);
        want = now;
    }
}

#[track_caller]
fn loose(address: u64, end: u64, unsized_ask: bool) -> Option<Arc<Shadow>> {
    let (start, len) = window_of(address, end, WINDOW);
    // A window that would begin in the first 64 KiB, for an ask above it
    // ([`NULL_PAGE`]): none either. One run refused every ask below
    // 0x10000 and still had the window at 0 (1.3 refreshes a frame, 5.6 MB,
    // 4.6 ms): an ask at 0x10000 or a little above, outside every buffer,
    // makes the 4 MiB window from 0 all the same. Such asks come from the
    // directory of title memory by address (`crate::memory`), which makes
    // a copy for a 64 KiB page a shader reached by a raw address (the
    // structure builder's stages reached page 0x10000) and asks for the page's start
    // without a length; on Wine 0x10000 holds a thread's stack ("a copy of
    // title memory spans a guard page ... copy=0x0+0x400000 region=0x11000").
    if start < NULL_PAGE {
        #[cfg(feature = "diagnostics")]
        say_null_ask(address, end - address, std::panic::Location::caller());
        NULL_ASKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // Memory the GPU owns: never mirror its bytes (issue #266). Clip the
    // window to the taken-free gap around the ask; an ask touching a taken
    // buffer gets no copy (callers leave the view null or the range unbound).
    let key = || {
        if !crate::regions::touches_taken(start as usize, len as usize) {
            return Some((start, len));
        }
        let gap = crate::regions::taken_gap(address as usize, (end - address) as usize);
        let gap = gap.and_then(|(lo, hi)| {
            clip_window_to_gap(start, len, address, end, lo as u64, hi as u64)
        });
        if gap.is_none() {
            crate::regions::refused(
                crate::regions::Refused::WindowPart,
                address as usize,
                (end - address) as usize,
            );
        }
        gap
    };
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        crate::host::note_used(&shadow.used);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    let caller = std::panic::Location::caller();
    let (shadow, made) = loose_window(
        &LOOSE,
        &MAKING_LOOSE,
        key,
        note,
        |start, len| make_window(start, len, address, end, caller),
        |shadow, start, len| shadow.owned == crate::regions::owned(start as usize, len as usize),
        |start, end| {
            if end - start > WINDOW {
                LONGEST_WINDOW.fetch_max(end - start, Ordering::Relaxed);
            }
            crate::descriptor::stage::changed(start, end);
        },
    )?;
    if made && !shadow.owned {
        crate::cardmem::placeline::note(&shadow);
    }
    Some(shadow)
}

fn make_window(
    start: u64,
    len: u64,
    address: u64,
    end: u64,
    caller: &'static std::panic::Location<'static>,
) -> Option<Arc<Shadow>> {
    // Memory the GPU owns: a window of its own in the card's memory, kept
    // for the run. Outside buffers there it shows bytes no buffer's copy
    // shares (said once: no such ask is expected, the title's pool holds
    // buffer and texture objects only).
    if crate::regions::owned(start as usize, len as usize) {
        crate::regions::refused(crate::regions::Refused::Window, address as usize, (end - address) as usize);
        return Shadow::owned_copy(start, len, true).map(Arc::new);
    }
    // Partly over a taken buffer (`crate::wcheap`): mirrored as any window,
    // its bytes there title memory's (counted, and said).
    if crate::regions::touches_taken(start as usize, len as usize) {
        crate::regions::window_over_taken(
            address as usize,
            (end - address) as usize,
            start as usize,
            len as usize,
            caller,
        );
    }
    let shadow = Arc::new(window_mirror(start, len, false)?);
    #[cfg(feature = "diagnostics")]
    if crate::bufobj::counts_miss(address as usize) {
        padded::window_made();
    }
    Some(shadow)
}

/// Spare 64 KiB lines in a window heap for the alias buffers
/// [`Shadow::on_element`] places: 65,536 % 12 == 4, so lines 0, 1 and 2 put
/// a stride-12 (`R32G32B32`) view on an element whatever its residue
/// (issue #266).
const GRID12_SLACK: u64 = 2 * (1 << 16);

/// A window's buffer placed at the start of a host heap of its own, mapped
/// for the CPU: the window's bytes on 64 KiB plus [`GRID12_SLACK`] spare, so
/// that [`Shadow::on_element`] can place the 64 KiB-shifted alias buffers a
/// typed view off the copy's element grid needs (stride-12 `R32G32B32` views
/// read through them instead of going null). Shaped as
/// [`Host::shared_buffer`]'s (write-back, CPU-mapped, unordered access) but
/// placed; falls back to a committed buffer with no alias lines when the
/// heap, the buffer or its mapping cannot be made.
fn heap_window_buffer(start: u64, len: u64) -> Option<(ID3D12Resource, *mut u8, Option<Lines>)> {
    let host = host()?;
    let size = len.next_multiple_of(1 << 16).max(1);
    // SAFETY: plain heap creation on a live device.
    let mut heap: Option<ID3D12Heap> = None;
    let made_heap = unsafe {
        host.device.CreateHeap(
            &D3D12_HEAP_DESC {
                SizeInBytes: size + GRID12_SLACK,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_CUSTOM,
                    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                    MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                    ..Default::default()
                },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            },
            &mut heap,
        )
    };
    let Some(heap) = made_heap.ok().and(heap) else {
        tracing::debug!(
            start = format_args!("{start:#x}"),
            len,
            "host copy: no heap for a loose window, a committed buffer as before"
        );
        let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Copies, len)?;
        return Some((buffer, data, None));
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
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
    let mut data = std::ptr::null_mut::<std::ffi::c_void>();
    // SAFETY: plain creation in a live heap, then mapping of a live buffer.
    let placed = unsafe {
        host.device
            .CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
            .and_then(|()| {
                let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                b.Map(0, None, Some(&mut data))
            })
    };
    let (Ok(()), Some(buffer)) = (placed, buffer) else {
        tracing::debug!(
            start = format_args!("{start:#x}"),
            len,
            "host copy: no placed buffer for a loose window, a committed buffer as before"
        );
        let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Copies, len)?;
        return Some((buffer, data, None));
    };
    if data.is_null() {
        tracing::debug!(
            start = format_args!("{start:#x}"),
            len,
            "host copy: a loose window buffer that maps to nothing, a committed buffer as before"
        );
        let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Copies, len)?;
        return Some((buffer, data, None));
    }
    crate::made::at("shared buffer", size);
    crate::host::MADE[2].fetch_add(1, Ordering::Relaxed);
    crate::host::MADE[3].fetch_add(size, Ordering::Relaxed);
    let lines = Lines {
        heap,
        // The copy's own bytes: aliases past them would read the spare
        // lines, never the copy (as the fed heap's: no undefined bytes).
        bytes: size,
        made: Mutex::new(Vec::new()),
        // Not the fed heap: never written in place by `LARP_HEAP_DIRECT`.
        mapped: 0,
    };
    Some((buffer, data.cast::<u8>(), Some(lines)))
}

fn window_mirror(start: u64, len: u64, card_only: bool) -> Option<Shadow> {
    // Mapped in the card's memory, with room (`WINDOW_MAPPED_MOST`).
    let mut spilled = false;
    let mapped = window_mapped_for(len, &mut spilled);
    let is_mapped = mapped.is_some();
    let (buffer, data, grid) = match mapped {
        Some((buffer, data)) => (buffer, data, None),
        None if card_only => return None,
        // A heap of its own for the 64 KiB-shifted alias buffers of
        // stride-12 views (or a committed buffer as before).
        None => {
            let (buffer, data, grid) = heap_window_buffer(start, len)?;
            (buffer, data, grid)
        }
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::trace!(
        start = format_args!("{start:#x}"),
        len,
        "host copy: of loose memory, made"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.mapped = is_mapped;
    shadow.lines = grid;
    if spilled {
        shadow.place.spilled();
    }
    Some(shadow)
}

/// Build the replacement before swapping the table entry. New bindings
/// refresh it normally; recorded lists retain the copy they bound.
pub(crate) fn place_move(copy: &Arc<Shadow>, bytes: u64, frame: u64) -> bool {
    let (start, len) = copy.span();
    let replacement = if copy.window {
        if MAPPED[0].load(Ordering::Relaxed) + bytes > WINDOW_MAPPED_MOST {
            return false;
        }
        window_mirror(start, len, true)
    } else {
        if CARD_BYTES[0].load(Ordering::Relaxed) + bytes > CARD_MOST {
            return false;
        }
        mirrored(start, len, true)
    };
    let Some(replacement) = replacement else { return false };
    let replacement = Arc::new(replacement);
    let old = if copy.window {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = map.get_mut(&(start, len)).filter(|s| Arc::ptr_eq(s, copy)) else {
            return false;
        };
        if !copy.place.recent(frame) {
            return false;
        }
        let old = std::mem::replace(entry, replacement);
        crate::descriptor::stage::changed(start, start + len);
        old
    } else {
        let mut map = buffers_mut();
        let Some(entry) = map.range_mut((start, 0)..=(start, usize::MAX))
            .map(|(_, entry)| entry)
            .find(|entry| entry.shadow.as_ref().is_some_and(|shadow| Arc::ptr_eq(shadow, copy)))
        else {
            return false;
        };
        if !copy.place.recent(frame) {
            return false;
        }
        let old = entry.shadow.replace(replacement.clone()).expect("matched the old shadow");
        crate::descriptor::stage::changed(start, entry.end);
        drop(map);
        CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&replacement));
        old
    };
    old.place.promoted();
    crate::host::retire(old);
    true
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod idle_sweep_tests {
    use super::*;

    #[test]
    fn empty_sweep_still_refreshes_the_ram_gate_without_a_lock() {
        let loose = RwLock::new(BTreeMap::<_, Arc<()>>::new());
        let mut sampled = false;
        let_go_idle_from(
            &loose,
            &Mutex::new(Vec::new()),
            |have_windows| {
                assert!(!have_windows);
                assert!(loose.try_write().is_ok());
                sampled = true;
                None
            },
            |_, _| panic!("checked an empty map"),
            |_| panic!("retired an empty batch"),
        );
        assert!(sampled);
    }

    #[test]
    fn handout_during_sampling_prevents_eviction_but_not_card_pruning() {
        let key = (1, 4);
        let loose = RwLock::new(BTreeMap::from([(key, Arc::new(4))]));
        let live = Arc::downgrade(&loose.read().unwrap()[&key]);
        let dead = Arc::new(0);
        let carded = Mutex::new(vec![Arc::downgrade(&dead), live.clone()]);
        drop(dead);
        let mut held = None;
        let_go_idle_from(
            &loose,
            &carded,
            |have_windows| {
                assert!(have_windows);
                held = Some(loose.try_write().unwrap()[&key].clone());
                Some(0)
            },
            |_, _| panic!("checked a window held by a second owner"),
            |_| panic!("retired a live window"),
        );
        assert!(Arc::ptr_eq(&loose.read().unwrap()[&key], &held.unwrap()));
        let cards = carded.lock().unwrap();
        assert_eq!(cards.len(), 1);
        assert!(cards[0].ptr_eq(&live));
    }

    #[test]
    fn eligibility_is_locked_and_retirement_uses_one_unlocked_batch() {
        for (available, expected_ms) in [(None, 10_000), (Some(0), 2_000), (Some(3 << 30), 5_000)] {
            let loose = RwLock::new(BTreeMap::from([
                ((1, 4), Arc::new(4)),
                ((2, 8), Arc::new(8)),
                ((3, 20), Arc::new(20)),
            ]));
            let mut retired = Vec::new();
            let_go_idle_from(
                &loose,
                &Mutex::new(Vec::new()),
                |_| available,
                |window, idle_ms| {
                    assert!(loose.try_read().is_err());
                    assert_eq!(idle_ms, expected_ms);
                    *window != 8
                },
                |gone| {
                    let map = loose.try_write().unwrap();
                    assert_eq!(map.len(), 1);
                    assert!(map.contains_key(&(2, 8)));
                    retired = gone;
                },
            );
            assert_eq!(retired, [Arc::new(4), Arc::new(20)]);
        }
    }

    #[test]
    fn idle_sweep_skips_write_lock_when_pre_filter_finds_no_candidates() {
        let key = (1, 4);
        let loose = RwLock::new(BTreeMap::from([(key, Arc::new(4))]));
        let dead = Arc::new(0);
        let carded = Mutex::new(vec![Arc::downgrade(&dead)]);
        drop(dead);
        // Hold a shared read guard across the sweep: if `let_go_idle_with`
        // attempted `loose.write()`, this would deadlock; instead it skips
        // the write lock and still prunes dead entries from `carded`.
        let _reader = loose.read().unwrap();
        let_go_idle_with(
            &loose,
            &carded,
            |have_windows| {
                assert!(have_windows);
                Some(0)
            },
            |_, _| false,
            |_, _| panic!("write-locked idle check ran with no candidates"),
            |_| panic!("retired an empty batch"),
        );
        assert!(carded.lock().unwrap().is_empty());
        assert_eq!(loose.read().unwrap().len(), 1);
    }
}

/// Lock-free `card_dirty` fast path and its acquire/release protocol,
/// ported from LarpCity PR #5646.
#[cfg(test)]
mod card_dirty_tests {
    use super::*;

    fn note_carded_in<T>(carded: &Mutex<Vec<std::sync::Weak<T>>>, shadow: &Arc<T>) {
        let mut carded = carded.lock().unwrap_or_else(|e| e.into_inner());
        carded.retain(|weak| weak.strong_count() > 0);
        carded.push(Arc::downgrade(shadow));
    }

    fn card_dirty_from<T>(
        carded: &Mutex<Vec<std::sync::Weak<T>>>,
        mut take: impl FnMut(&T) -> Vec<(usize, usize)>,
    ) -> Vec<(Arc<T>, Vec<(usize, usize)>)> {
        let carded = carded.lock().unwrap_or_else(|e| e.into_inner());
        carded
            .iter()
            .filter_map(|weak| weak.upgrade())
            .map(|shadow| {
                let ranges = take(&shadow);
                (shadow, ranges)
            })
            .filter(|(_, ranges)| !ranges.is_empty())
            .collect()
    }

    #[test]
    fn take_card_dirty_tracks_dirty_sent_and_active_counter_lifecycle() {
        let dirty = Mutex::new(Vec::new());
        let has_dirty = AtomicBool::new(false);
        let sent = Mutex::new(Vec::new());
        let has_sent = AtomicBool::new(false);
        let active_sent = AtomicUsize::new(0);

        // Idle fast path: neither hint set -> returns empty and leaves counter 0.
        assert!(take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 0, 1).is_empty());
        assert_eq!(active_sent.load(Ordering::Acquire), 0);

        // Mark dirty -> drains ranges, moves them to `sent` stamped with sent_as=5,
        // clears `has_dirty`, sets `has_sent`, and increments `active_sent` once.
        dirty.lock().unwrap().push((0, 64));
        dirty.lock().unwrap().push((128, 256));
        has_dirty.store(true, Ordering::Release);

        let drained = take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 0, 5);
        assert_eq!(drained, vec![(0, 64), (128, 256)]);
        assert!(!has_dirty.load(Ordering::Acquire));
        assert!(has_sent.load(Ordering::Acquire));
        assert_eq!(active_sent.load(Ordering::Acquire), 1);

        // Second dirty while `has_sent` is already true must NOT double-increment `active_sent`.
        dirty.lock().unwrap().push((256, 320));
        has_dirty.store(true, Ordering::Release);
        let drained2 = take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 4, 6);
        assert_eq!(drained2, vec![(256, 320)]);
        assert!(has_sent.load(Ordering::Acquire));
        assert_eq!(active_sent.load(Ordering::Acquire), 1);

        // Fetch advances to 5: entries at sent_as=5 expire, sent_as=6 remains -> active_sent stays 1.
        assert!(take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 5, 7).is_empty());
        assert_eq!(sent.lock().unwrap().len(), 1);
        assert!(has_sent.load(Ordering::Acquire));
        assert_eq!(active_sent.load(Ordering::Acquire), 1);

        // Fetch advances to 6: all `sent` entries expire -> clears `has_sent` and decrements back to 0.
        assert!(take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 6, 8).is_empty());
        assert!(sent.lock().unwrap().is_empty());
        assert!(!has_sent.load(Ordering::Acquire));
        assert_eq!(active_sent.load(Ordering::Acquire), 0);
    }

    /// Writers on several threads mark disjoint ranges of several cards
    /// ([`mark_card_dirty`], as `Shadow::card_changed`) while a sweeper runs
    /// [`card_dirty`]'s steps ([`card_sweep_due`], then per-card
    /// [`take_card_dirty`]) as often as it can. With one more sweep after the
    /// writers are done, every range marked was taken exactly once: none was
    /// left behind a hint cleared under it, none taken twice. When the fetches
    /// catch up, the sent notes go and the counter with them.
    #[test]
    fn concurrent_marks_against_sweeps_lose_no_dirty_range() {
        struct TestCard {
            id: usize,
            dirty: Mutex<Vec<(usize, usize)>>,
            has_dirty: AtomicBool,
            sent: Mutex<Vec<(usize, usize, u64)>>,
            has_sent: AtomicBool,
        }
        const CARDS: usize = 4;
        const WRITERS: usize = 8;
        const MARKS: usize = 2_000;

        let any_dirty = AtomicBool::new(false);
        let active_sent = AtomicUsize::new(0);
        let cards: Vec<Arc<TestCard>> = (0..CARDS)
            .map(|id| {
                Arc::new(TestCard {
                    id,
                    dirty: Mutex::new(Vec::new()),
                    has_dirty: AtomicBool::new(false),
                    sent: Mutex::new(Vec::new()),
                    has_sent: AtomicBool::new(false),
                })
            })
            .collect();
        let carded = Mutex::new(Vec::new());
        for card in &cards {
            note_carded_in(&carded, card);
        }
        // One sweep as `card_dirty` makes it, sent as `sent_as`, the fetches
        // merged up to the sweep before: (card, range) taken.
        let sweep = |sent_as: u64| -> Vec<(usize, (usize, usize))> {
            if !card_sweep_due(&any_dirty, &active_sent) {
                return Vec::new();
            }
            card_dirty_from(&carded, |c: &TestCard| {
                take_card_dirty(&c.dirty, &c.has_dirty, &c.sent, &c.has_sent, &active_sent, sent_as - 1, sent_as)
            })
            .into_iter()
            .flat_map(|(c, ranges)| ranges.into_iter().map(move |r| (c.id, r)))
            .collect()
        };

        let done = AtomicBool::new(false);
        // Writers and sweeper start together.
        let start = std::sync::Barrier::new(WRITERS + 1);
        let (mut taken, mut sweeps) = std::thread::scope(|s| {
            let writers: Vec<_> = (0..WRITERS)
                .map(|w| {
                    let (cards, any_dirty, start) = (&cards, &any_dirty, &start);
                    s.spawn(move || {
                        start.wait();
                        for i in 0..MARKS {
                            let n = w * MARKS + i;
                            let c = &cards[n % CARDS];
                            mark_card_dirty(&c.dirty, &c.has_dirty, any_dirty, n * 64, n * 64 + 16);
                        }
                    })
                })
                .collect();
            let sweeper = s.spawn(|| {
                let (mut taken, mut sweeps) = (Vec::new(), 1u64);
                start.wait();
                while !done.load(Ordering::Acquire) {
                    sweeps += 1;
                    taken.extend(sweep(sweeps));
                }
                (taken, sweeps)
            });
            for w in writers {
                w.join().expect("writer");
            }
            done.store(true, Ordering::Release);
            sweeper.join().expect("sweeper")
        });
        // The writers are done: the next sweep takes all that is left.
        sweeps += 1;
        taken.extend(sweep(sweeps));

        // Disjoint, non-touching ranges: none is joined with another.
        let mut expected: Vec<(usize, (usize, usize))> =
            (0..WRITERS * MARKS).map(|n| (n % CARDS, (n * 64, n * 64 + 16))).collect();
        expected.sort_unstable();
        taken.sort_unstable();
        assert_eq!(taken.len(), expected.len(), "ranges lost or taken twice");
        assert_eq!(taken, expected);
        assert!(!any_dirty.load(Ordering::Acquire));
        for c in &cards {
            assert!(!c.has_dirty.load(Ordering::Acquire));
            assert!(c.dirty.lock().unwrap().is_empty());
        }
        // Nothing was marked since: the next sweep finds nothing to take.
        assert!(sweep(sweeps + 1).is_empty());

        // Every fetch merged: the sent notes go, and the counter with them.
        assert!(
            card_dirty_from(&carded, |c: &TestCard| {
                take_card_dirty(&c.dirty, &c.has_dirty, &c.sent, &c.has_sent, &active_sent, u64::MAX, u64::MAX)
            })
            .is_empty()
        );
        assert_eq!(active_sent.load(Ordering::Acquire), 0);
        assert!(cards.iter().all(|c| !c.has_sent.load(Ordering::Acquire) && c.sent.lock().unwrap().is_empty()));
    }

    #[test]
    #[ignore]
    fn benchmark_card_dirty_clean_and_sparse_sweep() {
        use std::hint::black_box;
        use std::time::Instant;

        struct BenchCard {
            dirty: Mutex<Vec<(usize, usize)>>,
            has_dirty: AtomicBool,
            sent: Mutex<Vec<(usize, usize, u64)>>,
            has_sent: AtomicBool,
        }

        const CARDS: usize = 128;
        const CLEAN_ITERS: usize = 200_000;
        const SPARSE_ITERS: usize = 50_000;

        let any_dirty = AtomicBool::new(false);
        let active_sent = AtomicUsize::new(0);
        let cards: Vec<Arc<BenchCard>> = (0..CARDS)
            .map(|_| {
                Arc::new(BenchCard {
                    dirty: Mutex::new(Vec::new()),
                    has_dirty: AtomicBool::new(false),
                    sent: Mutex::new(Vec::new()),
                    has_sent: AtomicBool::new(false),
                })
            })
            .collect();
        let carded = Mutex::new(Vec::new());
        for c in &cards {
            note_carded_in(&carded, c);
        }

        // 1. Clean submission sweep (0 dirty, 0 active sent): old always locked CARDED + 2*N card mutexes.
        let t0 = Instant::now();
        let mut old_clean = 0usize;
        for step in 0..CLEAN_ITERS {
            let fetched = step as u64;
            let sent_as = fetched + 1;
            let res = card_dirty_from(&carded, |c: &BenchCard| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = std::mem::take(&mut *dirty);
                let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                sent.retain(|s| s.2 > fetched);
                sent.extend(ranges.iter().map(|&(a, b)| (a, b, sent_as)));
                ranges
            });
            old_clean += black_box(res.len());
        }
        let old_clean_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut new_clean = 0usize;
        for step in 0..CLEAN_ITERS {
            let fetched = step as u64;
            let sent_as = fetched + 1;
            let res = if !card_sweep_due(&any_dirty, &active_sent) {
                Vec::new()
            } else {
                card_dirty_from(&carded, |c: &BenchCard| {
                    take_card_dirty(&c.dirty, &c.has_dirty, &c.sent, &c.has_sent, &active_sent, fetched, sent_as)
                })
            };
            new_clean += black_box(res.len());
        }
        let new_clean_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_clean, new_clean);

        // 2. Sparse dirty sweep (2 of 128 cards marked dirty per submission): per-card hints skip 126 untouched cards.
        let t2 = Instant::now();
        let mut old_sparse = 0usize;
        for step in 1..=SPARSE_ITERS as u64 {
            for idx in [0usize, 64] {
                let mut dirty = cards[idx].dirty.lock().unwrap();
                dirty.push((0, 256));
            }
            let res = card_dirty_from(&carded, |c: &BenchCard| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = std::mem::take(&mut *dirty);
                let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                sent.retain(|s| s.2 > step - 1);
                sent.extend(ranges.iter().map(|&(a, b)| (a, b, step)));
                ranges
            });
            old_sparse += black_box(res.len());
        }
        let old_sparse_ms = t2.elapsed().as_secs_f64() * 1000.0;

        for c in &cards {
            c.sent.lock().unwrap().clear();
        }

        let t3 = Instant::now();
        let mut new_sparse = 0usize;
        for step in 1..=SPARSE_ITERS as u64 {
            for idx in [0usize, 64] {
                mark_card_dirty(&cards[idx].dirty, &cards[idx].has_dirty, &any_dirty, 0, 256);
            }
            let res = if !card_sweep_due(&any_dirty, &active_sent) {
                Vec::new()
            } else {
                card_dirty_from(&carded, |c: &BenchCard| {
                    take_card_dirty(&c.dirty, &c.has_dirty, &c.sent, &c.has_sent, &active_sent, step - 1, step)
                })
            };
            new_sparse += black_box(res.len());
        }
        let new_sparse_ms = t3.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_sparse, new_sparse);

        println!(
            "shadow card_dirty clean sweep ({CARDS} cards x {CLEAN_ITERS}): old={old_clean_ms:.2} ms -> new={new_clean_ms:.2} ms ({:.2}x)",
            old_clean_ms / new_clean_ms
        );
        println!(
            "shadow card_dirty sparse sweep (2/{CARDS} dirty x {SPARSE_ITERS}): old={old_sparse_ms:.2} ms -> new={new_sparse_ms:.2} ms ({:.2}x)",
            old_sparse_ms / new_sparse_ms
        );
    }
}

/// Mirror windows clipped to the taken-free gap, and the 64 KiB-shifted
/// alias lines for stride-12 views (issue #266).
#[cfg(test)]
mod taken_memory_tests {
    use super::*;

    #[test]
    fn loose_window_hit_shares_the_guard_and_keeps_the_copy_alive() {
        let key = (WINDOW, WINDOW);
        let windows = RwLock::new(BTreeMap::from([(key, Arc::new(AtomicUsize::new(0)))]));
        let making = Mutex::new(());
        let (held, made) = loose_window(
            &windows,
            &making,
            || Some(key),
            |s| {
                // Other lookups can proceed, but an idle sweep cannot remove it.
                assert!(windows.try_read().is_ok());
                assert!(windows.try_write().is_err());
                s.fetch_add(1, Ordering::Relaxed);
            },
            |_, _| panic!("made an existing window"),
            |_, _, _| unreachable!(),
            |_, _| panic!("invalidated on a hit"),
        )
        .unwrap();
        assert!(!made);
        assert_eq!(Arc::strong_count(&held), 2);
        let removed = windows.write().unwrap().remove(&key).unwrap();
        assert!(Arc::ptr_eq(&held, &removed));
        drop(removed);
        assert_eq!(held.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn loose_window_miss_rechecks_the_taken_gap_before_publication() {
        let base = (WINDOW, WINDOW);
        let clipped = (WINDOW, WINDOW / 2);
        let existing = Arc::new(1);
        let windows = RwLock::new(BTreeMap::from([(clipped, existing.clone())]));
        let making = Mutex::new(());
        // Model a registration in the gap between the fast read miss and the
        // serialized miss recheck. The ask is either clipped or refused.
        for after in [Some(clipped), None] {
            let first = std::cell::Cell::new(true);
            let got = loose_window(
                &windows,
                &making,
                || {
                    if first.replace(false) {
                        Some(base)
                    } else {
                        assert!(windows.try_write().is_err());
                        after
                    }
                },
                |_| assert!(after.is_some()),
                |_, _| panic!("created from a stale key"),
                |_, _, _| unreachable!(),
                |_, _| panic!("published a stale key"),
            );
            if after.is_some() {
                let (held, made) = got.unwrap();
                assert!(!made && Arc::ptr_eq(&held, &existing));
            } else {
                assert!(got.is_none());
            }
        }
    }

    #[test]
    fn loose_window_allocates_unlocked_and_discards_stale_key_on_retry() {
        let base = (WINDOW, WINDOW);
        let clipped = (WINDOW, WINDOW / 2);
        let windows = RwLock::new(BTreeMap::new());
        let making = Mutex::new(());
        let step = std::cell::Cell::new(0usize);
        let mut made_keys = Vec::new();
        let mut published = Vec::new();
        let (held, made) = loose_window(
            &windows,
            &making,
            || match step.get() {
                0 | 1 => {
                    step.set(step.get() + 1);
                    Some(base)
                }
                _ => {
                    assert!(windows.try_read().is_err());
                    Some(clipped)
                }
            },
            |s: &AtomicUsize| {
                s.fetch_add(1, Ordering::Relaxed);
            },
            |start, len| {
                // `windows` must be completely unlocked during allocation.
                assert!(windows.try_read().is_ok());
                assert!(windows.try_write().is_ok());
                made_keys.push((start, len));
                Some(Arc::new(AtomicUsize::new(0)))
            },
            |_, _, _| true,
            |lo, hi| {
                assert!(windows.try_read().is_err());
                published.push((lo, hi));
            },
        )
        .unwrap();
        assert!(made);
        assert_eq!(made_keys, vec![base, clipped]);
        assert_eq!(published, vec![(clipped.0, clipped.0 + clipped.1)]);
        assert!(Arc::ptr_eq(&held, &windows.read().unwrap()[&clipped]));
        assert!(!windows.read().unwrap().contains_key(&base));
        assert_eq!(held.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn loose_window_rechecks_ownership_after_a_transient_take() {
        let windows = RwLock::new(BTreeMap::new());
        let making = Mutex::new(());
        let mut attempts = 0;
        let (copy, made) = loose_window(
            &windows,
            &making,
            || Some((WINDOW, WINDOW)),
            |_| {},
            |_, _| {
                attempts += 1;
                // Only the first allocation observed a temporary GPU take.
                Some(Arc::new(attempts == 1))
            },
            |owned, _, _| !*owned,
            |_, _| {},
        ).unwrap();
        assert!(made && !*copy);
        assert_eq!(attempts, 2);
        assert_eq!(windows.read().unwrap().len(), 1);
    }

    #[test]
    fn a_take_near_the_end_of_a_multi_grid_window_finds_it() {
        let windows = BTreeMap::from([
            ((WINDOW, WINDOW), 1),
            ((WINDOW, 2 * WINDOW), 2),
            ((3 * WINDOW, WINDOW), 3),
        ]);
        let max = AtomicU64::new(2 * WINDOW);
        let hits: Vec<_> = overlapping_windows(&windows, 2 * WINDOW + 1, 3 * WINDOW, &max)
            .map(|(_, &value)| value)
            .collect();
        assert_eq!(hits, [2]);
    }

    #[test]
    fn loose_window_retries_after_failure_and_publishes_once_for_racing_asks() {
        let windows = RwLock::new(BTreeMap::new());
        let making = Mutex::new(());
        let key = (WINDOW, WINDOW);
        let failed = loose_window(
            &windows,
            &making,
            || Some(key),
            |_| panic!("noted a failed copy"),
            |_, _| None,
            |_, _, _| unreachable!(),
            |_, _| panic!("published a failed copy"),
        );
        assert!(failed.is_none() && windows.read().unwrap().is_empty());
        let published = AtomicUsize::new(0);
        let made_count = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    start.wait();
                    let (held, _) = loose_window(
                        &windows,
                        &making,
                        || Some(key),
                        |s: &AtomicUsize| {
                            s.fetch_add(1, Ordering::Relaxed);
                        },
                        |_, _| {
                            assert!(windows.try_read().is_ok());
                            made_count.fetch_add(1, Ordering::Relaxed);
                            Some(Arc::new(AtomicUsize::new(0)))
                        },
                        |_, _, _| true,
                        |lo, hi| {
                            assert_eq!((lo, hi), (WINDOW, 2 * WINDOW));
                            assert!(windows.try_read().is_err());
                            published.fetch_add(1, Ordering::Relaxed);
                        },
                    )
                    .unwrap();
                    assert!(Arc::ptr_eq(&held, &windows.read().unwrap()[&key]));
                });
            }
        });
        assert_eq!(made_count.load(Ordering::Relaxed), 1);
        assert_eq!(published.load(Ordering::Relaxed), 1);
        assert_eq!(windows.read().unwrap()[&key].load(Ordering::Relaxed), 4);
    }

    #[test]
    fn holding_entry_matches_holding_span_across_nested_buffers() {
        let mut map = BTreeMap::<(u64, usize), Entry<u32>>::new();
        let entry = |end: u64, id: u32| Entry {
            end,
            shadow: Some(id),
            taken: false,
            upload: false,
            object: None,
        };
        map.insert((0x1000, 1), entry(0x5000, 1));
        map.insert((0x2000, 2), entry(0x2800, 2));
        map.insert((0x3000, 3), entry(0x3400, 3));
        map.insert((0x6000, 4), entry(0x7000, 4));
        for (addr, end, expected) in [
            (0x1200, 0x1300, Some(((0x1000, 1), 1, 0x1000, 0x2000))),
            (0x2200, 0x2400, Some(((0x2000, 2), 2, 0x2000, 0x3000))),
            (0x2200, 0x2900, Some(((0x1000, 1), 1, 0x2800, 0x3000))),
            (0x3500, 0x4000, Some(((0x1000, 1), 1, 0x3400, 0x6000))),
            (0x6100, 0x6200, Some(((0x6000, 4), 4, 0x6000, u64::MAX))),
            (0x5000, 0x5100, None),
        ] {
            let got = holding_entry(&map, addr, end).map(|(k, e, from)| {
                (k, e.shadow.unwrap(), from, next_start_above(&map, addr))
            });
            assert_eq!(got, expected);
            assert_eq!(
                holding_span(&map, addr, end),
                expected.map(|(k, _, from, until)| (k, from, until))
            );
        }
    }

    #[test]
    fn outside_ranges_keeps_writes_across_gaps_and_skips_nested_writes() {
        let ranges = [(2, 5), (8, 10), (12, 20), (21, 24), (30, 36)];
        let busy = vec![(31, 33), (8, 9), (3, 14), (20, 21), (15, 17), (16, 19), (23, 30), (0, 2)];
        assert_eq!(
            outside_ranges(&ranges, busy),
            [(2, 3), (14, 15), (19, 20), (21, 23), (30, 31), (33, 36)]
        );
        assert_eq!(outside_ranges(&ranges, vec![]), ranges);
        assert!(outside_ranges(&ranges, vec![(0, 40)]).is_empty());
    }

    #[test]
    fn clip_window_to_gap_keeps_the_ask_covered_or_refuses_it() {
        // A 4 MiB window with the gap around it: unchanged.
        assert_eq!(
            clip_window_to_gap(0x1000_0000, 4 << 20, 0x1000_1000, 0x1000_2000, 0x1000_0000, 0x1040_0000),
            Some((0x1000_0000, 4 << 20))
        );
        // A taken buffer cutting the window's top: clipped, ask still covered.
        assert_eq!(
            clip_window_to_gap(0x1000_0000, 4 << 20, 0x1000_1000, 0x1000_2000, 0x1000_0000, 0x1020_0000),
            Some((0x1000_0000, 0x20_0000))
        );
        // A taken buffer raising the window's start: clipped, ask still covered.
        assert_eq!(
            clip_window_to_gap(0x1000_0000, 4 << 20, 0x1030_1000, 0x1030_2000, 0x1020_0000, 0x1040_0000),
            Some((0x1020_0000, 0x20_0000))
        );
        // The ask itself past the gap (a take raced the gap query): refused.
        assert_eq!(
            clip_window_to_gap(0x1000_0000, 4 << 20, 0x1000_1000, 0x1000_2000, 0x1020_0000, 0x1040_0000),
            None
        );
        // An empty clip: refused.
        assert_eq!(
            clip_window_to_gap(0x1000_0000, 4 << 20, 0x1000_1000, 0x1000_2000, 0x1040_0000, 0x1040_0000),
            None
        );
    }

    #[test]
    fn element_12_alias_lines_cover_every_window_offset() {
        // 65,536 % 12 == 4: lines 0, 1 and 2 shift the grid by 0, 4 and 8.
        assert_eq!(65536 % 12, 4);
        assert_eq!(GRID12_SLACK, 2 * 65536);
        for offset in (0..4 << 20).step_by(4) {
            let line = (0..3u64).find(|&k| k * 65536 <= offset && (offset - k * 65536) % 12 == 0);
            // Past the spare lines every 4-aligned offset is on some line's grid...
            if offset >= 2 * 65536 {
                let line = line.unwrap_or_else(|| panic!("offset {offset:#x} has no 64 KiB alias line"));
                assert!(line <= 2, "offset {offset:#x} needs line {line}, the heap has 0-2");
            }
            // ...and a residue only its own line holds never needs a higher one:
            // residue 4 is line 1's, residue 8 line 2's, residue 0 line 0's.
            if offset >= 2 * 65536 {
                let want = (offset % 12) / 4;
                assert_eq!(line, Some(want), "offset {offset:#x}");
            }
        }
    }
}

#[cfg(test)]
mod snapshot_pool_tests {
    use super::*;

    #[test]
    fn snapshot_pool_caps_at_kept_and_rejects_oversized_single_buffers() {
        let _drain = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
        give_back(Vec::with_capacity(SNAPSHOT_POOL_KEPT + 4096));
        assert!(POOL.lock().unwrap_or_else(|e| e.into_inner()).is_empty());

        for _ in 0..3 {
            give_back(Vec::with_capacity(30 << 20));
        }
        {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            let total: usize = pool.iter().map(Vec::capacity).sum();
            assert!(total <= SNAPSHOT_POOL_KEPT, "total {total} exceeded {SNAPSHOT_POOL_KEPT}");
            assert_eq!(pool.len(), 2);
        }

        let reused = pooled(20 << 20);
        assert!(reused.capacity() >= (20 << 20));
        assert_eq!(POOL.lock().unwrap_or_else(|e| e.into_inner()).len(), 1);
        drop(reused);
        let _drain = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
    }
}

#[cfg(test)]
mod wide_pool_tests {
    use super::cold_skip;
    use super::wide_for_each;
    use crate::watch::PAGE;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn wide_for_each_handles_empty_single_and_large_batches() {
        let sum = Arc::new(AtomicU64::new(0));
        let s = sum.clone();
        wide_for_each(Vec::<u64>::new(), move |v| {
            s.fetch_add(v, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 0);

        let s = sum.clone();
        wide_for_each(vec![42u64], move |v| {
            s.fetch_add(v, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 42);

        sum.store(0, Ordering::Relaxed);
        let items: Vec<u64> = (1..=512).collect();
        let s = sum.clone();
        wide_for_each(items, move |v| {
            s.fetch_add(v, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 512 * 513 / 2);
    }

    #[test]
    fn wide_for_each_supports_concurrent_callers_without_losing_items() {
        let handles: Vec<_> = (0..4u64)
            .map(|batch_idx| {
                std::thread::spawn(move || {
                    let sum = Arc::new(AtomicU64::new(0));
                    let items: Vec<u64> = (1..=200).map(|x| x + batch_idx * 1000).collect();
                    let expected: u64 = items.iter().sum();
                    let s = sum.clone();
                    wide_for_each(items, move |v| {
                        s.fetch_add(v, Ordering::Relaxed);
                    });
                    assert_eq!(sum.load(Ordering::Relaxed), expected);
                })
            })
            .collect();
        for h in handles {
            h.join().expect("caller thread panicked");
        }
    }

    #[test]
    fn plan_stale_spans_copies_only_contiguous_dirty_4k_runs_and_falls_back_safely() {
        const KERNEL_PAGE: usize = 4096;
        let base_page = 0x10_000usize;
        let start = base_page * PAGE;
        let len = 2 * PAGE;
        let mut copied = vec![0u64; 2];

        // First copy (taken == 0): must copy full range even if `subs` is present.
        let p0 = super::plan_stale_spans(
            start,
            len,
            &mut copied,
            None,
            start,
            start + len,
            10,
            &[(base_page, 10)],
            &[(base_page, 10, 0, 0x0002)],
            None,
        );
        assert_eq!(p0.runs, vec![(start, start + len)]);
        assert_eq!(copied, vec![10, 10]);

        // Sparse dirty 4 KiB bits (1, 2 coalesced -> 8 KiB; 5 -> 4 KiB) with prev_ask <= taken.
        let mask0 = (1u16 << 1) | (1u16 << 2) | (1u16 << 5);
        let p1 = super::plan_stale_spans(
            start,
            len,
            &mut copied,
            None,
            start,
            start + len,
            20,
            &[(base_page, 20)],
            &[(base_page, 20, 5, mask0)],
            None,
        );
        assert_eq!(
            p1.runs,
            vec![
                (start + KERNEL_PAGE, start + 3 * KERNEL_PAGE),
                (start + 5 * KERNEL_PAGE, start + 6 * KERNEL_PAGE),
            ]
        );
        assert_eq!(p1.runs.iter().map(|&(a, b)| b - a).sum::<usize>(), 3 * KERNEL_PAGE);

        // Trailing subpage 15 of page 0 + leading subpage 0 of page 1 merge cleanly across 64 KiB boundary.
        let p2 = super::plan_stale_spans(
            start,
            len,
            &mut copied,
            None,
            start,
            start + len,
            30,
            &[(base_page, 30), (base_page + 1, 30)],
            &[(base_page, 30, 15, 1u16 << 15), (base_page + 1, 30, 10, 1u16 << 0)],
            None,
        );
        assert_eq!(
            p2.runs,
            vec![(start + 15 * KERNEL_PAGE, start + 17 * KERNEL_PAGE)]
        );

        // prev_ask > taken -> conservatively falls back to full 64 KiB page.
        let p3 = super::plan_stale_spans(
            start,
            len,
            &mut copied,
            None,
            start,
            start + len,
            40,
            &[(base_page, 40)],
            &[(base_page, 40, 35, 1u16 << 1)],
            None,
        );
        assert_eq!(p3.runs, vec![(start, start + PAGE)]);

        // Promoted u16::MAX (e.g. guard/manual write) -> conservatively copies full 64 KiB page.
        let p4 = super::plan_stale_spans(
            start,
            len,
            &mut copied,
            None,
            start,
            start + len,
            50,
            &[(base_page, 50)],
            &[(base_page, 50, 40, u16::MAX)],
            None,
        );
        assert_eq!(p4.runs, vec![(start, start + PAGE)]);

        // Empty `subs` (guarded view / disabled 4k mode) -> conservatively copies full 64 KiB page.
        let p5 = super::plan_stale_spans(
            start,
            len,
            &mut copied,
            None,
            start,
            start + len,
            60,
            &[(base_page + 1, 60)],
            &[],
            None,
        );
        assert_eq!(p5.runs, vec![(start + PAGE, start + 2 * PAGE)]);
    }

    #[test]
    fn plan_stale_piece_spans_copies_only_dirty_4k_runs_clipped_to_pieces() {
        const KERNEL_PAGE: usize = 4096;
        let base_page = 0x20_000usize;
        let start = base_page * PAGE;
        let len = 2 * PAGE;
        let mut copied = vec![10u64; 2];
        let pieces = [
            (start + 2 * KERNEL_PAGE, start + 7 * KERNEL_PAGE),
            (start + 12 * KERNEL_PAGE, start + 20 * KERNEL_PAGE),
        ];
        // Page 0 has dirty bits 0 (outside pieces), 3, 4 (inside piece 0), 12 (inside piece 1);
        // Page 1 has bit 1 (offset 17 * 4K inside piece 1).
        let (runs, _) = super::plan_stale_piece_spans(
            start,
            len,
            &mut copied,
            &pieces,
            (start, start + len),
            20,
            &[(base_page, 20), (base_page + 1, 20)],
            &[
                (base_page, 20, 10, (1u16 << 0) | (1u16 << 3) | (1u16 << 4) | (1u16 << 12)),
                (base_page + 1, 20, 10, 1u16 << 1),
            ],
        );
        assert_eq!(
            runs,
            vec![
                (start + 3 * KERNEL_PAGE, start + 5 * KERNEL_PAGE),
                (start + 12 * KERNEL_PAGE, start + 13 * KERNEL_PAGE),
                (start + 17 * KERNEL_PAGE, start + 18 * KERNEL_PAGE),
            ]
        );

        // Conservative 0xFFFF promotion copies exact piece-clipped whole pages.
        let (fallback, _) = super::plan_stale_piece_spans(
            start,
            len,
            &mut copied,
            &pieces,
            (start, start + len),
            30,
            &[(base_page, 30)],
            &[(base_page, 30, 20, u16::MAX)],
        );
        assert_eq!(
            fallback,
            vec![
                (start + 2 * KERNEL_PAGE, start + 7 * KERNEL_PAGE),
                (start + 12 * KERNEL_PAGE, start + PAGE),
            ]
        );
    }

    #[test]
    fn cold_skip_skips_untouched_2mib_chunks_and_catches_new_writes() {
        let base_page = 0x40_000usize; // chunk-aligned (divisible by 32)
        let chunk_pages = cold_skip::CHUNK_PAGES;
        assert_eq!(base_page % chunk_pages, 0);
        let pages = 2 * chunk_pages; // 4 MiB = 2 chunks
        let start = base_page * PAGE;
        let len = pages * PAGE;
        let mut copied = vec![0u64; pages];
        let mut verified = vec![0u64; 2];

        let mut journal = cold_skip::Written::new();
        journal.insert(base_page + 3, 10);

        let mut written = Vec::new();
        let mut marks = Vec::new();
        journal.extend_noted(base_page, base_page + pages, Some(&mut marks), &mut written);

        // First walk: copied == 0 everywhere, so both chunks are walked (64 pages) and stamped fresh.
        let p1 = super::plan_stale_spans(
            start,
            len,
            &mut copied,
            Some(&mut verified),
            start,
            start + len,
            10,
            &written,
            &[],
            Some(&marks),
        );
        assert_eq!(p1.runs, vec![(start, start + len)]);
        assert_eq!(p1.walked, 64);
        assert_eq!(p1.passed, 0);

        // Second walk with unchanged journal marks: both 2 MiB chunks are skipped in O(1).
        written.clear();
        marks.clear();
        journal.extend_noted(base_page, base_page + pages, Some(&mut marks), &mut written);
        let p2 = super::plan_stale_spans(
            start,
            len,
            &mut copied,
            Some(&mut verified),
            start,
            start + len,
            11,
            &written,
            &[],
            Some(&marks),
        );
        assert!(p2.runs.is_empty());
        assert_eq!(p2.walked, 0);
        assert_eq!(p2.passed, 64);

        // Write a page inside chunk 1: chunk 0 is skipped (32 pages passed) while chunk 1 catches the write.
        let dirty_page = base_page + chunk_pages + 5;
        journal.insert(dirty_page, 12);
        written.clear();
        marks.clear();
        journal.extend_noted(base_page, base_page + pages, Some(&mut marks), &mut written);
        let p3 = super::plan_stale_spans(
            start,
            len,
            &mut copied,
            Some(&mut verified),
            start,
            start + len,
            12,
            &written,
            &[],
            Some(&marks),
        );
        assert_eq!(p3.passed, 32);
        assert_eq!(p3.walked, 32);
        assert_eq!(p3.runs, vec![(dirty_page * PAGE, (dirty_page + 1) * PAGE)]);
    }
}

#[cfg(test)]
mod wide_chunk_tests {
    use super::{Job, wide};
    use std::sync::{Arc, Mutex};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn wide_executes_empty_single_chunked_and_concurrent_batches() {
        wide(Vec::new());

        let one = Arc::new(AtomicUsize::new(0));
        let one_ref = one.clone();
        wide(vec![Box::new(move || {
            one_ref.fetch_add(1, Ordering::Relaxed);
        })]);
        assert_eq!(one.load(Ordering::Relaxed), 1);

        const N: usize = 96;
        let seen: Arc<Vec<AtomicUsize>> = Arc::new((0..N).map(|_| AtomicUsize::new(0)).collect());
        let jobs = (0..N)
            .map(|i| {
                let seen = seen.clone();
                Box::new(move || {
                    seen[i].fetch_add(1, Ordering::Relaxed);
                }) as Job
            })
            .collect();
        wide(jobs);
        for (i, c) in seen.iter().enumerate() {
            assert_eq!(c.load(Ordering::Relaxed), 1, "job {i} ran unexpected count");
        }

        std::thread::scope(|s| {
            for t in 0..4 {
                s.spawn(move || {
                    let count = Arc::new(AtomicUsize::new(0));
                    let jobs = (0..32)
                        .map(|_| {
                            let count = count.clone();
                            Box::new(move || {
                                count.fetch_add(1, Ordering::Relaxed);
                            }) as Job
                        })
                        .collect();
                    wide(jobs);
                    assert_eq!(count.load(Ordering::Relaxed), 32, "thread {t}");
                });
            }
        });
    }

    #[test]
    fn wide_handles_zero_and_one_job_batches() {
        for _ in 0..32 {
            wide(Vec::new());

            let ran = Arc::new(AtomicUsize::new(0));
            let ran_ref = ran.clone();
            wide(vec![Box::new(move || {
                ran_ref.fetch_add(1, Ordering::Relaxed);
            })]);
            assert_eq!(ran.load(Ordering::Relaxed), 1);
        }

        let single_ran = Arc::new(AtomicUsize::new(0));
        let single_ran_ref = single_ran.clone();
        let single_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wide(vec![Box::new(move || {
                if single_ran_ref.fetch_add(1, Ordering::Relaxed) == 0 {
                    panic!("single-job panic");
                }
            }) as Job]);
        }));
        assert!(single_panic.is_err());
        assert_eq!(single_ran.load(Ordering::Relaxed), 1);

        let both = Arc::new(AtomicUsize::new(0));
        let jobs = (0..2)
            .map(|_| {
                let both = both.clone();
                Box::new(move || {
                    both.fetch_add(1, Ordering::Relaxed);
                }) as Job
            })
            .collect();
        wide(jobs);
        assert_eq!(both.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn wide_stress_many_workers_tiny_batches_execute_once() {
        let warmup = Arc::new(AtomicUsize::new(0));
        let (w1, w2) = (warmup.clone(), warmup.clone());
        wide(vec![
            Box::new(move || {
                w1.fetch_add(1, Ordering::Relaxed);
            }),
            Box::new(move || {
                w2.fetch_add(1, Ordering::Relaxed);
            }),
        ]);
        assert_eq!(warmup.load(Ordering::Relaxed), 2);

        const WORKERS: usize = 8;
        const ROUNDS: usize = 500;
        std::thread::scope(|s| {
            for t in 0..WORKERS {
                s.spawn(move || {
                    for round in 0..ROUNDS {
                        let n = 1 + ((round + t) % 8);
                        let seen: Arc<Vec<AtomicUsize>> =
                            Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
                        let jobs = (0..n)
                            .map(|i| {
                                let seen = seen.clone();
                                Box::new(move || {
                                    seen[i].fetch_add(1, Ordering::Relaxed);
                                }) as Job
                            })
                            .collect();
                        wide(jobs);
                        for (i, count) in seen.iter().enumerate() {
                            assert_eq!(
                                count.load(Ordering::Relaxed),
                                1,
                                "worker {t} round {round} job {i}/{n} ran unexpected count"
                            );
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn wide_panic_runs_same_chunk_siblings_and_wakes_submitter() {
        // 64 jobs => chunk_size() == 4, so each 4-job slice is one claimed chunk.
        // Panics at 0, 5, 18, 63 cover first, middle, and last positions in a chunk.
        const N: usize = 64;
        let panic_indices = [0usize, 5, 18, 63];
        let seen: Arc<Vec<AtomicUsize>> = Arc::new((0..N).map(|_| AtomicUsize::new(0)).collect());
        let threads: Arc<Vec<Mutex<Option<std::thread::ThreadId>>>> =
            Arc::new((0..N).map(|_| Mutex::new(None)).collect());

        let jobs: Vec<Job> = (0..N)
            .map(|i| {
                let seen = seen.clone();
                let threads = threads.clone();
                let should_panic = panic_indices.contains(&i);
                Box::new(move || {
                    *threads[i].lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(std::thread::current().id());
                    seen[i].fetch_add(1, Ordering::Relaxed);
                    if should_panic {
                        panic!("intentional wide job panic at {i}");
                    }
                }) as Job
            })
            .collect();

        let concurrent_seen: Arc<Vec<AtomicUsize>> =
            Arc::new((0..N).map(|_| AtomicUsize::new(0)).collect());
        let concurrent_jobs: Vec<Job> = (0..N)
            .map(|i| {
                let concurrent_seen = concurrent_seen.clone();
                Box::new(move || {
                    concurrent_seen[i].fetch_add(1, Ordering::Relaxed);
                }) as Job
            })
            .collect();

        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| wide(jobs)));
            let _ = tx.send(res);
        });
        let (tx_other, rx_other) = std::sync::mpsc::channel();
        let handle_other = std::thread::spawn(move || {
            let res =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| wide(concurrent_jobs)));
            let _ = tx_other.send(res);
        });

        let res = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("wide() submitter hung after panicking chunk jobs");
        let err = res.expect_err("wide() should propagate the first job panic");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&'static str>().copied())
            .unwrap_or("");
        assert!(msg.starts_with("intentional wide job panic at "), "unexpected panic: {msg:?}");
        handle.join().expect("submitter wrapper thread failed");

        let res_other = rx_other
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("concurrent wide() submitter hung");
        assert!(res_other.is_ok(), "concurrent healthy batch should not inherit foreign panic");
        handle_other.join().expect("concurrent wrapper thread failed");

        for (i, count) in seen.iter().enumerate() {
            assert_eq!(count.load(Ordering::Relaxed), 1, "job {i} ran unexpected count");
        }
        for (i, count) in concurrent_seen.iter().enumerate() {
            assert_eq!(count.load(Ordering::Relaxed), 1, "concurrent job {i} ran unexpected count");
        }

        // Verify all 4 jobs in each panicking chunk shared the same thread and still ran.
        for chunk_start in [0usize, 4, 16, 60] {
            let first = threads[chunk_start]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .expect("chunk start ran");
            for offset in 1..4 {
                let sibling = threads[chunk_start + offset]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .expect("chunk sibling ran");
                assert_eq!(
                    sibling,
                    first,
                    "job {} should share chunk thread with {}",
                    chunk_start + offset,
                    chunk_start
                );
            }
        }

        // Verify pool workers survived and continue serving new batches without hanging.
        let after = Arc::new(AtomicUsize::new(0));
        let follow_up: Vec<Job> = (0..16)
            .map(|_| {
                let after = after.clone();
                Box::new(move || {
                    after.fetch_add(1, Ordering::Relaxed);
                }) as Job
            })
            .collect();
        let (tx2, rx2) = std::sync::mpsc::channel();
        let handle2 = std::thread::spawn(move || {
            wide(follow_up);
            let _ = tx2.send(());
        });
        rx2.recv_timeout(std::time::Duration::from_secs(5))
            .expect("worker pool hung on follow-up batch after panic");
        handle2.join().expect("follow-up wrapper thread failed");
        assert_eq!(after.load(Ordering::Relaxed), 16);
    }
}
