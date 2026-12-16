//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::collections::hash_map::Entry as HashEntry;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_shader::{ResourceType, RootType, UsedResource};

use crate::askwhy::{Ask, Who};
use crate::descriptor::host::{HeldView, HeldViewKind, Mirrored};
use crate::descriptor::{DecodedRecord, View};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::{HostPipeline, RectMode};
use crate::shadow::UploadUnavailable;
use crate::tablefill::Described;

mod water;

/// A missing copy may have a defined fallback. A refused upload must
/// instead drop the bind so the next draw can retry it.
type Lookup<T> = Result<Option<T>, UploadUnavailable>;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address, and the size the engine's setter stored
    /// for it right before the bind (`crate::rootsize`; 0: none).
    View(u64, u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// What a depth view does with its texture ([`depth_state`]): writes it
/// or only tests it, as the legacy state of each
/// (`crate::host::HostList::uses`).
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;

thread_local! {
    /// While a stage's tables are walked (`State::bind`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// The grid of pixels last read after a draw on this thread
    /// (`State::cells_after`): the host list, the target and the grid's
    /// first slot. The next draw there takes it as its "before".
    #[cfg(feature = "diagnostics")]
    static CELLS_READ: std::cell::Cell<(usize, usize, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
    /// While a draw or dispatch is prepared (`State::bind`): the title
    /// textures its views move to unordered access, and those it reads
    /// through a view in another format that is a view of the texture
    /// itself (`crate::formatviews`).
    static CAST_USE_DIRTY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CAST_USE: std::cell::RefCell<CastUse> = const {
        std::cell::RefCell::new(CastUse {
            written: Vec::new(),
            #[cfg(feature = "diagnostics")]
            read: Vec::new(),
            #[cfg(feature = "diagnostics")]
            both: false,
        })
    };
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

// A buffer range a shader names through an unordered access view is given
// to shaders as written (snapshot before the submission, compare and write
// back after) only if that shader's code can store to buffers. The title
// binds buffers its shaders only read through such views, and every range
// declared costs a snapshot and a compare of its bytes: 3.97 GB a frame in
// 31 submissions, 0.49 s of snapshots and 0.28 s of comparing.

/// What the quad sample mask does to a draw ([`State::quad_class`]).
#[derive(Clone, Copy)]
enum Quad {
    /// Every pixel of the quad as the pipeline's own sample mask has it: drawn
    /// with the pipeline.
    Whole,
    /// Bit `(x & 1) | (y & 1) << 1` set: the pixel at window position (x, y)
    /// has a sample enabled; and whether a pixel has some of its samples but
    /// not all (drawn as if all were: the variant kills whole pixels).
    Pixels(u32, bool),
}

/// Diagnostics: the quad sample mask's counts ([`quad_report`]).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum QuadN {
    /// Per frame: masks set, of them not all enabled, of those put back by a
    /// pipeline set before a draw used them, and of those a draw used (of
    /// several set before one draw, the last).
    Set,
    SetOther,
    ResetUnused,
    UsedSets,
    /// Per frame: draws with a mask other than their pipeline's, by the
    /// pixels of the quad it enables (none: drawn for what their first stage
    /// stores), then 1 to 4.
    Pixels0,
    Pixels1,
    Pixels2,
    Pixels3,
    Pixels4,
    /// Per frame: of those, drawn with the variant, drawn whole, and with a
    /// pixel of only some of its samples; draws not recorded (no pixel).
    Variant,
    Whole,
    Partial,
    Skipped,
    /// Since the start: pixel programs' variants translated, of programs the
    /// console depth-tests before they run, of those storing through views;
    /// variant pipelines made, of them given a pixel stage.
    Translated,
    TranslatedFirst,
    TranslatedFirstStores,
    Made,
    MadeStage,
}

#[cfg(feature = "diagnostics")]
static QUAD: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];

#[cfg(feature = "diagnostics")]
fn quad_count(n: impl Into<usize>, by: u64) {
    QUAD[n.into()].fetch_add(by, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
impl From<QuadN> for usize {
    fn from(n: QuadN) -> usize {
        n as usize
    }
}

/// Diagnostics: a pixel program's quad mask variant was translated; whether the
/// console depth-tests the program before it runs, and whether it stores.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_translated(first: bool, stores: bool) {
    quad_count(QuadN::Translated, 1);
    if first {
        quad_count(QuadN::TranslatedFirst, 1);
        if stores {
            quad_count(QuadN::TranslatedFirstStores, 1);
        }
    }
}

/// Diagnostics: a quad mask variant pipeline was made; whether it was given a
/// pixel stage.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_made(stage: bool) {
    quad_count(QuadN::Made, 1);
    if stage {
        quad_count(QuadN::MadeStage, 1);
    }
}

/// Diagnostics: each distinct quad sample mask value, the first time it is set
/// (at most 1,024 of them).
#[cfg(feature = "diagnostics")]
fn quad_value_seen(mask: u64) {
    use std::sync::atomic::AtomicBool;
    thread_local! {
        static RECENT: [std::cell::Cell<Option<u64>>; 16] = const { [const { std::cell::Cell::new(None) }; 16] };
    }
    static FULL: AtomicBool = AtomicBool::new(false);
    static SEEN: std::sync::Mutex<Option<crate::host::FastSet<u64>>> = std::sync::Mutex::new(None);
    if FULL.load(Ordering::Relaxed) {
        return;
    }
    let slot = (mask.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize;
    if RECENT.with(|recent| recent[slot].replace(Some(mask))) == Some(mask) {
        return;
    }
    let first = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(Default::default);
        let first = seen.len() < 1024 && seen.insert(mask);
        if seen.len() == 1024 {
            FULL.store(true, Ordering::Relaxed);
        }
        first
    };
    if first {
        let fields = [0, 1, 2, 3].map(|i| format!("{:#06x}", (mask >> (16 * i)) & 0xffff));
        tracing::debug!(
            frame = crate::frame::current(),
            "quad sample mask: first set: {mask:#018x} (by pixel of the quad, x even y even, x odd y even, x even y \
             odd, x odd y odd: {})",
            fields.join(" ")
        );
    }
}

/// The quad sample mask lines (diagnostics), per frame and since the start.
#[cfg(feature = "diagnostics")]
fn quad_report(frames: f64) {
    use QuadN::*;
    let take = |n: QuadN| QUAD[n as usize].swap(0, Ordering::Relaxed) as f64 / frames;
    let [set, other, reset, used] = [Set, SetOther, ResetUnused, UsedSets].map(take);
    let [p0, p1, p2, p3, p4] = [Pixels0, Pixels1, Pixels2, Pixels3, Pixels4].map(take);
    let [variant, whole, partial, skipped] = [Variant, Whole, Partial, Skipped].map(take);
    let total = |n: QuadN| QUAD[n as usize].load(Ordering::Relaxed);
    tracing::debug!(
        "  quad sample mask, per frame: {set:.1} set ({other:.1} not all enabled, {used:.1} of those used by a draw, \
         {reset:.1} put back by a pipeline set before any draw used them); draws with a mask other than their \
         pipeline's: {:.1} by the pixels of the quad enabled: 1 {p1:.1}, 2 {p2:.1}, 3 {p3:.1}, 4 (fewer samples) \
         {p4:.1}, none {p0:.1} (drawn for their stores); {variant:.1} drawn with the variant, {whole:.1} drawn whole \
         (its variant not made yet, or none), {partial:.1} with a pixel of only some of its samples enabled (drawn as \
         all of them); {skipped:.1} draws not recorded (no pixel enabled); since the start: {} pixel programs' \
         variants translated ({} of programs the console depth-tests before they run, {} of those storing through \
         views, which the variant runs for pixels the depth test rejects), {} variant pipelines made ({} given a pixel \
         stage)",
        p0 + p1 + p2 + p3 + p4,
        total(Translated),
        total(TranslatedFirst),
        total(TranslatedFirstStores),
        total(Made),
        total(MadeStage),
    );
}

/// Default-on runtime optimization flag (mirrors Whiskey's `optimization`).
fn opt_flag(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| {
        !matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false")
    })
}

static PROMOTED_SRV_STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static PROMOTED_TABLE_SRV_STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Bundles bound from the list's cache, bundles made, views copied into
/// them; table UAVs bound, of those null (no view of the shader's kind);
/// sampler tables bound, of those moved to stay inside the heap.
static PROMOTED_MORE_STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
const BUNDLE_HIT: usize = 0;
const BUNDLE_MADE: usize = 1;
const BUNDLE_VIEWS: usize = 2;
const UAV_BOUND: usize = 3;
const UAV_NULL: usize = 4;
const SAMPLER_TABLES: usize = 5;
const SAMPLER_MOVED: usize = 6;
const UAV_NULL_ZERO: usize = 7;
const UAV_NULL_LIVE: usize = 8;
const SRV_MISMATCH_LIVE: usize = 9;
// Preserve the aggregate counters. A null binding with no decoded view
// is different from a successfully decoded descriptor of the wrong kind.
const UAV_NO_ROOT: usize = 10;
const UAV_OUTSIDE_TABLE: usize = 11;
const UAV_NO_RECORD: usize = 12;
const UAV_STAGE_FAILED: usize = 13;
const UAV_NO_VIEW: usize = 14;
const SRV_TYPED_RAW: usize = 15;

fn contiguous_bundle(slots: &[u32]) -> Option<u32> {
    let &first = slots.first()?;
    slots.iter().enumerate().all(|(i, &slot)| first.checked_add(i as u32) == Some(slot))
        .then_some(first)
}

// A 2D descriptor cannot be bound to a Texture2DArray declaration.
// Rebuild an explicit one-slice view with the original mip, plane and LOD.
// Never guess an element format for an untyped ByteAddressBuffer.
fn array_view(view: &View, expected: u8) -> Option<View> {
    use windows::Win32::Graphics::Direct3D12::*;
    match *view {
        View::Shader(resource, Some(mut words)) if expected == 7
            && words[1] == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32 => {
            words[1] = D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32;
            words.copy_within(6..8, 8);
            words[6] = 0;
            words[7] = 1;
            Some(View::Shader(resource, Some(words)))
        }
        View::Unordered(resource, 0, Some(mut words)) if expected == 0x47
            && words[1] == D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32 => {
            words[1] = D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32;
            words[5] = words[3];
            words[3] = 0;
            words[4] = 1;
            Some(View::Unordered(resource, 0, Some(words)))
        }
        _ => None,
    }
}

#[test]
fn array_adaptation_keeps_plane_and_lod_and_bundle_order() {
    assert_eq!(contiguous_bundle(&[2, 3, 4]), Some(2));
    assert_eq!(contiguous_bundle(&[3, 2]), None);
    assert_eq!(contiguous_bundle(&[u32::MAX, 0]), None);
    let view = View::Shader(0, Some([41, 4, 0, 0, 2, 5, 1, 99, 0, 0]));
    let Some(View::Shader(_, Some(words))) = array_view(&view, 7) else { panic!() };
    assert_eq!(&words[4..], &[2, 5, 0, 1, 1, 99]);
    assert!(array_view(&view, 10).is_none());
}

fn note_shape_mismatch(uav: bool, expected: u8, actual: u8) {
    if !crate::cardzones::draws_by_pipeline() {
        return;
    }
    if uav {
        if actual == 0 {
            PROMOTED_MORE_STATS[UAV_NULL_ZERO].fetch_add(1, Ordering::Relaxed);
        } else {
            PROMOTED_MORE_STATS[UAV_NULL_LIVE].fetch_add(1, Ordering::Relaxed);
        }
    } else if actual != 0 {
        PROMOTED_MORE_STATS[SRV_MISMATCH_LIVE].fetch_add(1, Ordering::Relaxed);
        if (expected, actual) == (10, 11) {
            PROMOTED_MORE_STATS[SRV_TYPED_RAW].fetch_add(1, Ordering::Relaxed);
        }
    }
    if actual != 0 {
        static LOGGED: std::sync::Mutex<Vec<(bool, u8, u8)>> = std::sync::Mutex::new(Vec::new());
        let key = (uav, expected, actual);
        let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() < 16 && !seen.contains(&key) {
            seen.push(key);
            tracing::info!(
                uav,
                expected = format_args!("{expected:#04x}"),
                actual = format_args!("{actual:#04x}"),
                "promoted table view: live slot shape mismatch (fell back to null)"
            );
        }
    }
}

#[inline]
fn inc_promoted_more(idx: usize, n: u64) {
    if crate::cardzones::draws_by_pipeline() {
        PROMOTED_MORE_STATS[idx].fetch_add(n, Ordering::Relaxed);
    }
}

/// The slots a bundle's run of consecutive dynamic slots is cut from, taken
/// from the heap this many at once (a bundle longer than that: its own).
const BUNDLE_SLOTS_AT_ONCE: u32 = 64;

#[inline]
fn inc_promoted_srv(idx: usize) {
    if crate::cardzones::draws_by_pipeline() {
        PROMOTED_SRV_STATS[idx].fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn inc_promoted_table_srv(idx: usize) {
    if crate::cardzones::draws_by_pipeline() {
        PROMOTED_TABLE_SRV_STATS[idx].fetch_add(1, Ordering::Relaxed);
    }
}

#[allow(dead_code)]
pub(crate) fn promoted_srv_report(frames: f64) {
    let s: [f64; 12] = std::array::from_fn(|i| PROMOTED_SRV_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if s.iter().sum::<f64>() > 0.0 {
        tracing::info!(
            "promoted root SRVs (LARP_CARD_TIMES), per frame: fed_direct={:.1} fed_pad_cpu={:.1} fed_pad_gpu={:.1} \
             cache_hit={:.1} upload_direct={:.1} upload_padded={:.1} shadow_direct={:.1} shadow_pad_gpu={:.1} \
             shadow_pad_cpu={:.1} const_direct={:.1} const_padded={:.1} zeros={:.1}",
            s[0], s[1], s[11], s[2], s[3], s[4], s[5], s[6], s[10], s[7], s[8], s[9]
        );
    }
    let t: [f64; 10] =
        std::array::from_fn(|i| PROMOTED_TABLE_SRV_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if t.iter().sum::<f64>() > 0.0 {
        tracing::info!(
            "promoted table SRVs space2 (LARP_CARD_TIMES), per frame: raw_fed_hit={:.1} raw_fed_new={:.1} \
             raw_staged={:.1} raw_cache={:.1} raw_other={:.1} tex_quick={:.1} tex_take={:.1} tex_other={:.1} \
             null_empty={:.1} shape_mismatch={:.1}",
            t[0], t[1], t[2], t[9], t[3], t[4], t[5], t[6], t[7], t[8]
        );
    }
    let m: [f64; 16] = std::array::from_fn(|i| PROMOTED_MORE_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if m.iter().sum::<f64>() > 0.0 {
        tracing::info!(
            "promoted bundles, table UAVs and sampler tables (LARP_CARD_TIMES), per frame: bundle_hit={:.1} \
             bundle_made={:.1} bundle_views_copied={:.1} uav_bound={:.1} uav_null={:.1} \
             (null_slot={:.1} live_mismatch={:.1}) srv_live_mismatch={:.1} sampler_tables={:.1} \
             sampler_moved={:.1} uav_no_root={:.2} uav_outside_table={:.2} uav_no_record={:.2} \
             uav_stage_failed={:.2} uav_no_view={:.2} srv_typed_raw={:.1}",
            m[0], m[1], m[2], m[3], m[4], m[7], m[8], m[9], m[5], m[6],
            m[UAV_NO_ROOT], m[UAV_OUTSIDE_TABLE], m[UAV_NO_RECORD], m[UAV_STAGE_FAILED], m[UAV_NO_VIEW], m[SRV_TYPED_RAW]
        );
    }
}

/// The indirect lines (diagnostics): root views inside list blocks, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_report(frames: f64) {
    split_report(frames);
    quad_report(frames);
    let views = UPLOAD_VIEWS[0].swap(0, Ordering::Relaxed);
    let bytes = UPLOAD_VIEWS[1].swap(0, Ordering::Relaxed);
    if views > 0 {
        tracing::debug!(
            "  root views inside a block their list handed out (the list's allocation method): {:.1} a frame, {:.3} MB \
             a frame of blocks shown from the list's upload memory, no copy of title memory",
            views as f64 / frames,
            bytes as f64 / 1e6 / frames,
        );
    }
}

/// Diagnostics: an unordered access view a command binds, as
/// [`State::note_views`] tells them apart: title memory `[start, end)`, or a
/// texture by the title's resource (a placed one by its memory's address).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewKey {
    Range(u64, u64),
    Texture(usize),
}

#[cfg(feature = "diagnostics")]
impl ViewKey {
    /// Whether the two name memory in common.
    fn meets(&self, other: &ViewKey) -> bool {
        match (self, other) {
            (ViewKey::Range(a, b), ViewKey::Range(c, d)) => a < d && c < b,
            (ViewKey::Texture(a), ViewKey::Texture(b)) => a == b,
            _ => false,
        }
    }
}

/// Diagnostics: a view bound in a host list: the title's barrier calls
/// ordering execute-indirect recorded into the list before its last bind,
/// and the barrier calls of any kind before its last bind by a command
/// that may store, if one did (`crate::barriers::epochs`).
#[cfg(feature = "diagnostics")]
struct Bound {
    key: ViewKey,
    ordering: u64,
    stored: Option<u64>,
}

/// Diagnostics: the unordered access views bound in one host list (its
/// number, [`HostList::id`]), whether an indirect execution of the title's
/// record was recorded into it, and the keys of the command in hand.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Views {
    list: u64,
    bound: Vec<Bound>,
    indirect: bool,
    keys: Vec<ViewKey>,
}

#[cfg(feature = "diagnostics")]
impl crate::host::Reuse for Views {
    fn reuse(&mut self) {
        self.list = 0;
        self.bound.reuse();
        self.indirect = false;
        self.keys.reuse();
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires D3D12; two real shader-visible heaps, no title"]
fn every_rebound_stride_table_lives_until_the_list_is_released() {
    let list = crate::host::host().unwrap().new_list().unwrap();
    let heaps = [crate::descriptor::test_view_heap(), crate::descriptor::test_view_heap()];
    let mut state = Box::<State>::default();
    for heap in &heaps {
        state.set_heaps(&[std::ptr::from_ref(heap.as_ref()).cast()]);
        let host = heap.host().unwrap();
        assert_eq!(state.heap_buffers(&list), host.strides_gpu());
    }
    for heap in &heaps {
        assert!(list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
    list.close();
    list.release();
    for heap in &heaps {
        assert!(!list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
    let host_pointers: Vec<usize> = heaps
        .iter()
        .map(|heap| std::ptr::from_ref(heap.host().unwrap()) as usize)
        .collect();
    {
        let mut guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = guard.get_or_insert_with(Default::default);
        for &at in &host_pointers {
            picks.entry(at).or_insert_with(Picks::default);
        }
    }
    drop(heaps);
    let guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
    for &at in &host_pointers {
        assert!(
            !guard.as_ref().is_some_and(|picks| picks.contains_key(&at)),
            "a destroyed heap's picks must go"
        );
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The bound targets as one number, for the zones of the card's time
    /// (`crate::cardzones::mark`): another set, another zone.
    targets_key: u64,
    /// What the bound depth view needs of its texture ([`depth_state`]):
    /// `DEPTH_WRITE` or `DEPTH_READ`.
    depth_state: u32,
    /// The host list's last uses of its textures (`HostList::uses_key`)
    /// and the depth view's use when the targets were last noted as used:
    /// while both are the same they are not noted again
    /// ([`State::targets_used`]). Dropped whenever the targets are set.
    targets_noted: Option<((u64, u64), u32)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// Whether the title set a topology since the last reset.
    topology_set: bool,
    /// The topology last sent to the host, if the title set one.
    host_topology: Option<u32>,
    /// Graphics fixed-function state (topology, targets, viewports, scissors,
    /// blend factor, stencil ref, depth bounds) is deferred until the next
    /// graphics draw (`State::flush_replay`), avoiding COM calls and RTV/DSV
    /// creation on empty, trailing `end_at_write`, or compute-only lists.
    pending_replay: bool,
    /// A foreign pass (`after_foreign`, `twin_out` plane pass) may have left
    /// non-null targets bound on the host list; cleared by `flush_replay`.
    dirty_targets: bool,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// the render target and depth handles, viewports, scissors, blend
    /// factor and stencil reference.
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The views those handles named when the title set the targets: what
    /// the host list is given when the targets are set on it again
    /// ([`State::set_again`]), whatever the title wrote into the
    /// descriptors since.
    target_views: Vec<crate::descriptor::RtvRecord>,
    depth_view: Option<crate::descriptor::RtvRecord>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The quad sample mask the title set since it last set a pipeline
    /// ([`State::set_quad_mask`]); none: the pipeline's own sample mask on all
    /// four pixels of the quad. A host list that continues this one after a
    /// cut needs nothing of it: every draw picks its pipeline and sets the
    /// mask's dword ([`State::quad_pipeline`]).
    quad_mask: Option<u64>,
    /// What the mask does to a draw with the host pipeline at this address
    /// ([`State::quad_class`]), until the title sets a mask or a pipeline.
    quad_classed: Option<(usize, Quad)>,
    /// The pixels of the quad the draw being bound enables, for its pixel
    /// stage's dword (`larp_shader::emit::USER_QUAD_MASK`).
    quad_bits: u32,
    /// Diagnostics: a quad sample mask not all enabled was set and no draw has
    /// used it yet.
    #[cfg(feature = "diagnostics")]
    quad_unused: bool,
    /// Diagnostics: the unordered access views bound in the host list
    /// ([`State::note_views`]).
    #[cfg(feature = "diagnostics")]
    views: Views,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// The root arguments the host list has under those root signatures.
    sent: Sent,
    host_heaps: [usize; 2],
    /// The host list ([`HostList::id`]) and the view heap's table (its GPU
    /// address) that [`State::heap_buffers`] and [`State::view_shifts`] last
    /// asked the list about: a bind of the same takes no lock of the list's.
    heap_tables: [(u64, u64); 2],
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// The host resources of the views made at single slots of the list's
    /// own that its tables' lists name (views not staged, unsigned twins):
    /// held until the list has run.
    held: Vec<HeldResource>,
    /// The state's place in the order of lists
    /// (`crate::descriptor::stage::Live`): live from its first bind of
    /// tables through lists until the list has run or is reset, so the
    /// staged slots its lists name stay what they show meanwhile, with
    /// nothing held for them.
    live: crate::descriptor::stage::Live,
    /// The staged slots the host list's tables named and made readable
    /// ([`Seen`]).
    seen: Seen,
    /// Root UAVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none, 0) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_uav_slots: crate::host::FastMap<(usize, u64, u64), RootSlot>,
    /// Graphics, compute: by root parameter, the view table the title bound
    /// there last, what describes it, and the list of a transient one
    /// ([`SlotTable`]).
    table_slots: [Vec<SlotTable>; 2],
    /// The lists of the title's persistent tables, direct-indexed for dense
    /// table indices (`0..PERSISTENT_FAST`), with a hash-map fallback for any
    /// higher index: avoids per-draw hash lookups in `stage_lists`.
    persistent_fast: Vec<Option<Box<Built>>>,
    persistent: crate::host::FastMap<u32, Box<Built>>,
    /// Recycled persistent tables, bounded by count and retained bytes.
    built_pool: BuiltPool,
    /// What stands in a list's place while [`State::stand`] has it: a list
    /// is taken out and put back by its pointer, at every bind of a table.
    lent: Option<Box<Built>>,
    /// Single dynamic slots the list took and has not used yet, and the
    /// title heap they are of.
    singles: SingleSlots,
    /// The raw view of each scratch chunk that holds lists, by the title
    /// heap and the chunk's buffer: its dynamic slot; under chunk 0, the
    /// slot that reads zeros for null constant views
    /// ([`State::null_constants`]).
    list_views: crate::host::FastMap<(usize, usize), u32>,
    /// Per-list cache of single-slot SRV/UAV views created by [`State::view_entry`]
    /// for fed-heap `bytes` entries, keyed by `(heap_key, record_words, kind)`.
    /// Eliminates ~2,500 redundant `CreateShaderResourceView` + slot allocations/frame.
    byte_views: crate::host::FastMap<(usize, [u64; 4], u8), u32>,
    /// Per-list cache of single-table stage `Source::Own` scratch placements for
    /// standing tables with `built.bytes` overlapping `table_plan.slot_bits`,
    /// keyed by `(built_chunk, built_offset, table_plan_ptr)` -> `(chunk, offset, len)`.
    own_cache_list: u64,
    own_table_cache: crate::host::FastMap<(usize, u64, usize), (usize, u64, usize)>,
    /// 1-entry MRU for `list_views`: `(heap_key, chunk, view_slot)`.
    last_list_view: (usize, usize, u32),
    /// Per-list scratch-word slab sub-allocator for [`State::place`].
    place_slab: PlaceSlab,
    /// Cached `stage::region_in(&host.heap)` result for `self.heaps[0]`:
    /// `(title_heap_ptr, staged_here)`.
    last_staged_heap: (usize, bool),
    /// 1-entry MRU host command signature for `execute_indirect`, avoiding
    /// 3x thread-local `RefCell` scans per indirect draw.
    last_sig: (u32, u32, Option<CachedSig>),
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// The blocks the list handed out to the title (`list.rs`,
    /// `allocate_upload`) since its reset.
    upload_blocks: Vec<UploadBlock>,
    /// The host lists the recording was continued on (cuts at waits).
    part: u64,
    /// Vectors a bind fills and empties again ([`Scratch`]).
    scratch: Scratch,
    /// Host copies the list's draws found by address ([`Memo`]).
    memo: Memo,
    /// What the host list's vertex buffers and its index buffer were recorded
    /// from ([`InputKey`]); none: the next draw that reads them records them.
    input_vertex: Option<InputKey>,
    input_index: Option<InputKey>,
    /// The host copies those recordings named (whether the index buffer's,
    /// the copy, the address and bytes asked): a draw that records nothing
    /// again still notes its use of each ([`crate::shadow::Shadow::used_by`]).
    input_copies: Vec<(bool, std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// Cached zero-GS `TOPO(19)` expanded indirect argument buffer for the
    /// current `(host_list_id, host_list_indirect_epoch, kind, stride, max, arguments, count)`.
    rect_indirect_cache: Option<RectIndirectCache>,
    /// `(list.id(), Arc::as_ptr(fed_copy))` once this list has already held
    /// the fed heap copy, avoiding redundant `Shadow::refresh` calls on
    /// subsequent `BYTES_IN_HEAP` / fed-heap constant entries in release builds.
    fed_held: (u64, usize),
    /// `HostList::id` for which `kept_ptrs`, `noted_pipelines`, and `kept_unk` apply (`larpcity/larp#4234`).
    kept_list: u64,
    /// Raw COM pointers already kept on `kept_list`.
    kept_ptrs: crate::host::FastSet<usize>,
    /// PSO raw pointers whose name has already been recorded on `kept_list`.
    noted_pipelines: crate::host::FastSet<usize>,
    /// Buffered free-threaded `IUnknown` holds flushed via `HostList::keep_batch`.
    kept_unk: Vec<KeptUnk>,
    /// `(HostList::id, refresh_epoch, indirect_epoch, stage::seq)` for which `cbv_gpu_cache` holds
    /// resolved 256-byte-aligned GPU VAs for promoted static table CBVs.
    cbv_cache_key: (u64, u64, u64, u64),
    cbv_gpu_cache: crate::host::FastMap<(u64, u32), u64>,
    /// Raw SRV slots backed by CPU fills, scoped by the same key as CBVs.
    const_raw_srv: crate::host::FastMap<(usize, u64, u32), u32>,
    /// `(HostList::id, refresh_epoch, stage::seq, objects_emptied)` for which
    /// `srv_gpu_cache` holds resolved 16-byte-aligned `(gpu_va, bias)` pairs for
    /// promoted static constant-offset table buffer SRVs keyed by `(i, generation, max_bytes)`.
    srv_cache_key: (u64, u64, u64, u64),
    srv_gpu_cache: crate::host::FastMap<(u32, u32, u32), (u64, u32)>,
    /// Per-list cache of CPU-padded scratch GPU VAs for truncated fed-heap
    /// promoted SRVs keyed by `(title_addr, view_len, max_bytes)`.
    fed_srv_pad_cache: crate::host::FastMap<(u64, u32, u32), u64>,
    /// `(HostList::id, refresh_epoch, indirect_epoch, stage::seq, objects_emptied)`
    /// scoping `srv_pad_gpu_cache` and `fed_pad_gpu_cache`. Invalidated whenever
    /// any barrier, dispatch, copy, clear, or UAV-writing draw runs on the list,
    /// so consecutive draws inside the same render pass reuse the GPU-padded
    /// `card_constants` snapshot without repeating `CopyBufferRegion` + barriers.
    srv_pad_gpu_key: (u64, u64, u64, u64, u64),
    srv_pad_gpu_cache: crate::host::FastMap<(u32, u32, u32), (u64, u32)>,
    fed_pad_gpu_cache: crate::host::FastMap<(u64, u32, u32), u64>,
    /// Per-list cache of dynamic `HostHeap` `(slot, bias)` descriptors for Tier-3
    /// fed-heap raw table SRVs keyed by `(heap_key, title_addr, view_len)`.
    fed_table_srv_cache: crate::host::FastMap<(usize, u64, u32), (u32, u32)>,
    /// `(list_id, refresh_epoch, stage_seq, objects_emptied, stage_moved)` for
    /// `table_srv_slot_cache`.
    table_srv_cache_key: (u64, u64, u64, u64, u64),
    /// Per-list cache of dynamic `HostHeap` `(slot, bias)` descriptors for non-staged
    /// Tier-3 table SRVs keyed by `(heap_key, record_i, record_gen, encoded_shape)`.
    table_srv_slot_cache: crate::host::FastMap<(usize, u32, u32, u8), PromotedTableSlot>,
    /// Immutable stand-ins are reusable only until a view is published.
    placeholder_slots: crate::host::FastMap<(usize, u32, u32, u8), PlaceholderSlot>,
    placeholder_epoch: u64,
    /// Lazy per-list shape-matched null SRV/UAV slots keyed by `(heap_key, encoded_shape)`.
    null_shape_slots: crate::host::FastMap<(usize, u8), u32>,
    /// Per-list cache of the bundles of promoted table views made: the
    /// source slots of a bundle's views in order, then the heap's key, to
    /// the first of the consecutive dynamic slots they were copied to.
    /// Emptied when the state's dynamic slots are given back (a reset).
    bundle_cache: crate::host::FastMap<BundleSlots, u32>,
    /// The dynamic slots bundles are cut from ([`State::bundle_run`]).
    bundle_slots: SingleSlots,
    /// A bundle's source slots, while it is bound.
    bundle_scratch: BundleSlots,
    /// Bounded 2-way per-list cache of resolved read-only promoted stage bindings
    /// (`promoted_srvs`, `promoted_table_srvs`, `promoted_bundle`, `promoted_cbvs`),
    /// invalidated in O(1) on any epoch, write, texture-readiness, heap, or reset change.
    promoted_stage_cache: PromotedStageCache,
    /// Atomic per-table snapshot of promoted descriptor records taken under
    /// `crate::list::table_reading(i)` before resolving a stage's promoted
    /// bindings, preventing cross-frame tearing with concurrent table rewrites.
    promoted_records: Vec<(u8, u32, [u64; 4])>,
}

/// Free-threaded D3D12 `IUnknown` hold buffered on `State` until list close/cut.
pub(crate) struct KeptUnk(pub(crate) usize, pub(crate) windows::core::IUnknown);
// SAFETY: D3D12 PSO and root-signature COM interfaces are free-threaded.
unsafe impl Send for KeptUnk {}

/// Dense direct-index capacity for persistent descriptor tables (`State::persistent_fast`).
const PERSISTENT_FAST: usize = 256;

/// Cached host `ID3D12CommandSignature` kept on `State` for fast `execute_indirect`.
struct CachedSig(ID3D12CommandSignature);
// SAFETY: D3D12 command signatures are immutable free-threaded COM interfaces.
unsafe impl Send for CachedSig {}

/// Cached zero-GS expanded indirect argument record on the current host list.
struct RectIndirectCache {
    list_id: u64,
    epoch: u64,
    kind: u32,
    stride: u32,
    max: u32,
    arguments: u64,
    count: Option<u64>,
    buffer: ID3D12Resource,
    offset: u64,
    dst_stride: u32,
}
// SAFETY: D3D12 resources are free-threaded COM objects.
unsafe impl Send for RectIndirectCache {}

/// What a recording of the vertex buffers or the index buffer on a host list
/// rests on, beside the title's own set calls (which empty the note): the
/// list and its refreshes ([`HostList::refresh_key`]: another host list has
/// nothing set, and after the list's refreshes were emptied each copy is
/// asked again), the count of changes and the frame the host copies were
/// found at (as [`Memo`] keeps its answers), and the pipeline's vertex slots
/// (0 for the index buffer).
type InputKey = ((u64, u64), u64, u64, u32);

/// The host resource of a view made at a single slot of a list's own
/// ([`State::held`]).
struct HeldResource(#[allow(dead_code)] ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HeldResource {}

/// The repeat check found a skipped push of `what` (at `at`, under the
/// note `note`) missing: counted, the first 16 said.
#[cfg(feature = "diagnostics")]
fn repeat_differs(what: &str, at: u64, note: u64) {
    use crate::descriptor::host::drawstat;
    drawstat::add(drawstat::REPEAT_DIFFERENT, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            note,
            "bind path check: {what} was skipped as a repeat but its list does not have it (the first 16 are said)"
        );
    }
}

/// Who asks the bind path for a host copy by address, for the counts
/// (`drawstat::FINDS` + this, but for the last).
#[derive(Clone, Copy)]
enum Asker {
    Vertex,
    Index,
    RootCbv,
    ViewBias,
    Constants,
    Indirect,
    /// A buffer view of a table, resolved by `buffer_copy` (one or two
    /// finds).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    TableView,
    /// Counted apart (`drawstat::FIND_ROOT_SRV`).
    RootSrv,
}

impl Asker {
    #[cfg(feature = "diagnostics")]
    fn words(self) -> &'static str {
        match self {
            Asker::Vertex => "a vertex buffer",
            Asker::Index => "an index buffer",
            Asker::RootCbv => "a root constant view",
            Asker::RootSrv => "a root shader resource view",
            Asker::ViewBias => "a root view's bias",
            Asker::Constants => "a table's constant view",
            Asker::Indirect => "indirect arguments or count",
            Asker::TableView => "a table's buffer view",
        }
    }
}

/// Slots of a [`Memo`].
const MEMO_SLOTS: usize = 64;
/// Inline MRU span entries in a [`Memo`], matching any `[address, end)` inside
/// a registered non-object buffer's valid `holding_span` `(from, until, entry_end)`
/// without hashing or touching `shadow::BUFFERS`.
const MEMO_RANGES: usize = 16;

/// The host copies `crate::shadow::find` gave a list's draws, by span
/// ([`Memo::range_bounds`]/[`Memo::range_shadows`]) and by exact `(address, length)`
/// ([`Memo::slots`]); bytes of the fed heap are answered ahead of both ([`Memo::find_ref`]).
/// An answer stands while no change was told (`crate::descriptor::stage::seq`:
/// every change of what `find` answers for an address is told, `crate::shadow`),
/// in the frame it was given in. Emptied when the count moves or the frame
/// changes (at the next ask), and when the list's tables are done or its state
/// cleared.
#[derive(Default)]
struct Memo {
    /// Hot flat Structure-of-Arrays `(from, until, entry_end)` bounds scanned
    /// linearly without loading `Arc<Shadow>` pointers until a hit.
    range_bounds: [(u64, u64, u64); MEMO_RANGES],
    range_shadows: [Option<std::sync::Arc<crate::shadow::Shadow>>; MEMO_RANGES],
    range_count: usize,
    slots: Vec<Option<(u64, u64, std::sync::Arc<crate::shadow::Shadow>)>>,
    /// Slots that hold an answer.
    filled: usize,
    /// The count of changes and the frame the answers were given at.
    seq: u64,
    frame: u64,
}

impl Memo {
    fn clear(&mut self) {
        if self.range_count > 0 {
            for s in &mut self.range_shadows[..self.range_count] {
                *s = None;
            }
            self.range_count = 0;
        }
        if self.filled > 0 {
            self.slots.iter_mut().for_each(|s| *s = None);
            self.filled = 0;
        }
    }

    /// The copy `crate::shadow::find(address, len)` gives now: kept, or
    /// found and kept, borrowed without cloning the `Arc`.
    #[track_caller]
    fn find_ref(&mut self, address: u64, len: u64, asker: Asker) -> Lookup<&std::sync::Arc<crate::shadow::Shadow>> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(not(feature = "diagnostics"))]
        let _ = asker;
        // Bytes of the fed heap: its one copy, which every title buffer in
        // the heap answers with and no change replaces
        // (`crate::descriptor::host::fed_bytes`): no lookup, nothing kept.
        if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_FED, 1);
                let stamp = crate::descriptor::stage::seq();
                let fresh = crate::shadow::find(address, len);
                resolved_check::compare(
                    asker.words(),
                    "the fed heap",
                    address,
                    len,
                    stamp,
                    None,
                    Some((fed, address, len)),
                    fresh.as_ref().map(|f| (f, address, len)),
                );
            }
            return Ok(Some(fed));
        }
        let Some(end) = address.checked_add(len.max(1)) else {
            return Ok(None);
        };
        // Before the find: a change it does not see moves the count after.
        let seq = crate::descriptor::stage::seq();
        let frame = crate::frame::current();
        if seq != self.seq || frame != self.frame {
            self.clear();
            self.seq = seq;
            self.frame = frame;
        }
        // Fast path: scan flat `(from, until, end)` bounds (hits indirect/vertex/
        // index/CBV/UAV draws at any offset inside the same buffer in ~3 ns with
        // zero RwLock/BTreeMap and zero Arc loads until hit).
        let rc = self.range_count;
        let mut hit_idx = None;
        for (idx, &(from, until, entry_end)) in self.range_bounds[..rc].iter().enumerate() {
            if from <= address && address < until && end <= entry_end {
                hit_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = hit_idx {
            if idx != 0 {
                self.range_bounds.swap(0, idx);
                self.range_shadows.swap(0, idx);
            }
            let shadow = self.range_shadows[0].as_ref().unwrap();
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_MEMO, 1);
                let fresh = crate::shadow::find(address, len);
                resolved_check::compare(
                    asker.words(),
                    "the draw state's memo",
                    address,
                    len,
                    self.seq,
                    None,
                    Some((shadow, address, len)),
                    fresh.as_ref().map(|f| (f, address, len)),
                );
            }
            shadow.used_again();
            return Ok(self.range_shadows[0].as_ref());
        }
        if self.slots.is_empty() {
            self.slots.resize_with(MEMO_SLOTS, || None);
        }
        let h = (address ^ address >> 17 ^ len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let i = (h >> 58) as usize % MEMO_SLOTS;
        if let Some((a, l, shadow)) = &self.slots[i]
            && *a == address
            && *l == len
        {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_MEMO, 1);
                let fresh = crate::shadow::find(address, len);
                resolved_check::compare(
                    asker.words(),
                    "the draw state's memo",
                    address,
                    len,
                    self.seq,
                    None,
                    Some((shadow, address, len)),
                    fresh.as_ref().map(|f| (f, address, len)),
                );
            }
            shadow.used_again();
            return Ok(self.slots[i].as_ref().map(|(_, _, s)| s));
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(
            match asker {
                Asker::RootSrv => drawstat::FIND_ROOT_SRV,
                asker => drawstat::FINDS + asker as usize,
            },
            1,
        );
        let Some((found, from, until, entry_end)) = crate::shadow::try_find_with_span(address, len)? else {
            return Ok(None);
        };
        // If `try_find_with_span` returned a real buffer span (more than this single byte),
        // insert at front of the MRU range array so subsequent offsets in the same buffer hit O(1).
        if until > address.saturating_add(1) {
            let limit = self.range_count.min(MEMO_RANGES - 1);
            if self.range_count < MEMO_RANGES {
                self.range_count += 1;
            }
            for j in (1..=limit).rev() {
                self.range_bounds[j] = self.range_bounds[j - 1];
                self.range_shadows.swap(j - 1, j);
            }
            self.range_bounds[0] = (from, until, entry_end);
            self.range_shadows[0] = Some(found);
            return Ok(self.range_shadows[0].as_ref());
        }
        if self.slots[i].is_none() {
            self.filled += 1;
        }
        self.slots[i] = Some((address, len, found));
        Ok(self.slots[i].as_ref().map(|(_, _, s)| s))
    }

    /// The copy `crate::shadow::find(address, len)` gives now: kept, or
    /// found and kept.
    #[track_caller]
    fn find(&mut self, address: u64, len: u64, asker: Asker) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
        // Index and indirect inputs already drop the draw on either miss.
        self.find_ref(address, len, asker).ok().flatten().cloned()
    }
}

/// Diagnostics builds: every kept answer
/// used is compared with the one found now; differences counted, the first
/// few said.
#[cfg(feature = "diagnostics")]
mod resolved_check {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::descriptor::host::drawstat;
    use crate::shadow::Shadow;

    /// A kept answer (`kept`: copy, address, bytes) against the one found
    /// now (`fresh`), for `asker`, kept by `cache` with the count of
    /// changes at `stamp`: a memo's (`range` none: any change since empties
    /// it), or a staged view's, the count up to which no change told met
    /// its `range`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compare(
        asker: &str,
        cache: &str,
        address: u64,
        len: u64,
        stamp: u64,
        range: Option<(u64, u64)>,
        kept: Option<(&Arc<Shadow>, u64, u64)>,
        fresh: Option<(&Arc<Shadow>, u64, u64)>,
    ) {
        drawstat::add(drawstat::CHECK_COMPARED, 1);
        let same = match (kept, fresh) {
            (Some(k), Some(f)) => Arc::ptr_eq(k.0, f.0) && k.1 == f.1 && k.2 == f.2,
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        // A change told since the stamp that could account for it: the
        // kept answer may be one a change on another thread replaced
        // meanwhile. None: a change of the answer was not told (the
        // premise of the kept answers).
        let now = crate::descriptor::stage::seq();
        let told = match range {
            Some(range) => crate::descriptor::stage::met_since(stamp, range),
            None => now != stamp,
        };
        drawstat::add(if told { drawstat::CHECK_DIFFERENT_TOLD } else { drawstat::CHECK_DIFFERENT }, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let copy = |c: Option<(&Arc<Shadow>, u64, u64)>| match c {
                Some((s, a, l)) => {
                    let (start, bytes) = s.span();
                    format!("copy {} of {start:#x}+{bytes:#x} ({}), read {a:#x}+{l:#x}", s.id(), s.placement())
                }
                None => "none".into(),
            };
            tracing::warn!(
                address = format_args!("{address:#x}"),
                len,
                stamp,
                now,
                told,
                "bind path check: {cache} kept for {asker} another host copy than a find gives now: kept {}, found {} \
                 (the first 16 are said)",
                copy(kept),
                copy(fresh),
            );
        }
    }
}

/// The temporaries of a bind, kept with the list's state so later binds
/// can reuse them (a run's profile: heap allocation 6% of the recording
/// threads' samples). Each is emptied where it is filled; what one holds
/// between binds is never read.
#[derive(Default)]
struct Scratch {
    /// A stage's user-data dwords ([`State::bind`]).
    values: Vec<u32>,
    /// The tables' user-data dwords of a stage that reads its tables
    /// through lists, by root parameter ([`State::table_lists`]).
    made: Vec<(u8, u32)>,
    /// [`State::memory_ready`]: the root views' addresses and the root
    /// constants.
    addresses: Vec<u64>,
    constants: Vec<u32>,
    /// [`State::set_targets`]: the host's render target views.
    rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    // Allocate on first use. Each stage can then borrow the rest of State
    // while moving just one pointer out and back.
    tables: Option<Box<TableScratch>>,
}

/// Temporary data for the tables of one shader stage.
#[derive(Default)]
struct TableScratch {
    words: Vec<u32>,
    starts: Vec<Placed>,
    selected: Vec<u32>,
    twins: Vec<(u32, View, View)>,
    viewed: Vec<(u32, ResourceType, usize)>,
    kinds: Vec<Option<ResourceType>>,
    snapshot: TableSnapshot,
}

/// One bind's persistent records, copied while the rewrite guard is held.
/// Indexed by layout entry. Unvisited entries in a sparse capture are
/// scratch and must never be used to satisfy a later bind.
/// Half views can also name slots outside the layout.
#[derive(Default)]
struct TableSnapshot {
    entries: Vec<[u64; 4]>,
    halves: Vec<[u64; 4]>,
}

impl TableSnapshot {
    fn capture(
        &mut self,
        built: &Built,
        all: bool,
        dirty: u8,
        reads: Reads<'_>,
        halves: &[u32],
        mut read: impl FnMut(u32) -> [u64; 4],
    ) {
        if all {
            self.entries.clear();
            self.entries.extend(built.entries.iter().map(|&e| read(e & crate::tablefill::INDEX)));
        } else {
            // A standing list only visits named or selected slots. Keep the
            // walk sparse even when one slot of a large table is owed.
            if self.entries.len() < built.entries.len() {
                self.entries.resize(built.entries.len(), [0; 4]);
            }
            // Until an invalidation can add owed work, only the work loop
            // and the stage's byte views can consume layout records. Keep
            // the latter's slot mask conservative (it can include non-bytes).
            // Half views have their own capture below.
            let slots = if built.lasts_mask & dirty != 0 {
                None
            } else if built.bytes.is_empty() {
                Some(&[][..])
            } else {
                reads.slot_bits
            };
            let needed = |at: usize| {
                slots.map_or(u64::MAX, |bits| {
                    built.owing.get(at).copied().unwrap_or(0) | bits.get(at).copied().unwrap_or(0)
                })
            };
            let mut take = |k: u32| {
                if let Some(&i) = built.at.get(k as usize)
                    && i != 0
                {
                    self.entries[usize::from(i) - 1] = read(k);
                }
            };
            for (at, mut bits) in reads.bits.iter().copied().enumerate() {
                bits &= needed(at);
                while bits != 0 {
                    take(at as u32 * 64 + bits.trailing_zeros());
                    bits &= bits - 1;
                }
            }
            for &k in reads.picks {
                if !reads.names(k) && needed(k as usize / 64) & (1 << (k % 64)) != 0 {
                    take(k);
                }
            }
        }
        self.halves.clear();
        self.halves.extend(halves.iter().map(|&dword| read(dword / 8)));
    }
}

/// Resolve the captured generation, including constants encoded in the record.
fn decoded_view(record: Option<DecodedRecord>) -> Option<View> {
    match record? {
        DecodedRecord::Constant(address, size) => Some(View::Constant(address, size)),
        DecodedRecord::Staged(r) => crate::descriptor::view_of_record(&r),
    }
}

#[inline]
fn table_record(table: u64, in_heap: u32, k: u32) -> [u64; 4] {
    if k < in_heap {
        crate::descriptor::record_words(table + u64::from(k) * 32)
    } else {
        [0; 4]
    }
}

/// Keep the 32-byte record in the entry walk. An out-of-line call here
/// returns it through a stack slot immediately before the carry comparison.
#[inline(always)]
fn bind_record(captured: Option<&[[u64; 4]]>, table: u64, in_heap: u32, i: usize, k: u32) -> [u64; 4] {
    match captured {
        Some(entries) => entries[i],
        None => table_record(table, in_heap, k),
    }
}

#[derive(Clone, Default)]
struct SingleSlots {
    heap: usize,
    remaining: std::ops::Range<u32>,
}

#[derive(Clone, Copy)]
struct PlaceholderSlot {
    slot: u32,
    bias: u32,
}

#[derive(Clone, Copy)]
struct PromotedTableSlot {
    slot: u32,
    bias: u32,
    /// A texture write expires readiness, leaving the descriptor and any
    /// bundle that copied it intact. Other steady lifetimes are in the key.
    steady: Option<Steady>,
    texture_writes: u64,
}

impl PromotedTableSlot {
    fn buffer(slot: u32, bias: u32) -> Self {
        Self { slot, bias, steady: Some(Steady::Read), texture_writes: 0 }
    }

    fn reuse(
        &mut self,
        kind: ResourceType,
        already_readable: bool,
        texture_writes: u64,
        make_readable: impl FnOnce() -> Lookup<Steady>,
    ) -> Result<(u32, u32), UploadUnavailable> {
        // UAV writes are declared at every bind, even for a steady view.
        let ready = match self.steady {
            None => false,
            Some(Steady::Texture) => self.texture_writes == texture_writes,
            Some(_) => true,
        };
        if !already_readable && (kind == ResourceType::Uav || !ready) {
            self.steady = make_readable()?;
            self.texture_writes = texture_writes;
        }
        Ok((self.slot, self.bias))
    }
}

/// Why a promoted table view resolved to a null slot.
///
/// The promoted stage cache replays a stage's arguments while its epochs and
/// table snapshots are unchanged. A null the descriptor bytes ask for is
/// fixed by them. A null that stands in for a view that could not be found
/// or made now is not: for example, a mip view refused before its first
/// publication becomes real without advancing any epoch the cache keys on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PromotedNull {
    /// The bytes describe no view of this shape: no table root, an entry past
    /// the table, no record, an empty constant or a view of another shape.
    Described,
    /// Nothing usable now (refused, gone, out of scratch, no shadow copy).
    /// Bind the null for this draw and resolve again at the next bind.
    Missed,
}

impl PromotedNull {
    #[inline]
    fn mark(self, steady_out: &mut bool) {
        if self == Self::Missed {
            *steady_out = false;
        }
    }
}

/// A refusal and a missing record both bind a null for this draw. An
/// unavailable upload instead aborts the bind without publishing a slot.
enum PromotedTake {
    Staged(crate::descriptor::stage::Taken),
    Direct(View),
    Null,
}

fn promoted_take(got: crate::descriptor::stage::Got, steady_out: &mut bool) -> Option<PromotedTake> {
    use crate::descriptor::stage::Got;
    match got {
        Got::Staged(taken) => Some(PromotedTake::Staged(taken)),
        Got::Direct(view) | Got::Other(view) => Some(PromotedTake::Direct(view)),
        Got::Unavailable => None,
        Got::Refused(_) | Got::Gone => {
            PromotedNull::Missed.mark(steady_out);
            Some(PromotedTake::Null)
        }
    }
}

// Eight views and the two heap/kind tag words fit inline.
type BundleSlots = smallvec::SmallVec<[u32; 10]>;

fn resolve_bundle_entries(
    bundle: &crate::pipeline::host::BundlePlan,
    slots: &mut [u32],
    shifts_out: &mut u32,
    steady_out: &mut bool,
    mut resolve: impl FnMut(u8, u32, u8, &mut bool) -> Option<(u32, u32)>,
) -> bool {
    for &(at, shift_idx, table_slot, entry, encoded_shape) in &bundle.entries {
        let Some((slot, bias)) = resolve(table_slot, entry, encoded_shape, steady_out) else { return false };
        let Some(to) = slots.get_mut(usize::from(at)) else { return false };
        *to = slot;
        if shift_idx != 0xFF {
            *shifts_out |= ((bias >> 2) & 3) << (2 * u32::from(shift_idx));
        }
    }
    true
}

/// The arguments one stage resolved, to be cached if every one was steady.
#[derive(Clone, Copy)]
struct PendingStage {
    epoch: PromotedStageEpoch,
    tables: [PromotedTableSnapshot; PROMOTED_STAGE_MAX_TABLES],
    table_count: u8,
    args: [PromotedStageArg; PROMOTED_STAGE_MAX_ARGS],
    srv_table_len: u8,
    total_len: u8,
    all_steady: bool,
}

impl PendingStage {
    fn new(
        epoch: PromotedStageEpoch,
        tables: [PromotedTableSnapshot; PROMOTED_STAGE_MAX_TABLES],
        table_count: u8,
    ) -> Self {
        Self {
            epoch,
            tables,
            table_count,
            args: [PromotedStageArg::default(); PROMOTED_STAGE_MAX_ARGS],
            srv_table_len: 0,
            total_len: 0,
            all_steady: true,
        }
    }

    /// Record the next argument. SRV and table arguments precede the CBVs.
    #[inline]
    fn push(&mut self, arg: PromotedStageArg, steady: bool) {
        self.all_steady &= steady;
        self.args[usize::from(self.total_len)] = arg;
        self.total_len += 1;
        if arg.kind != Arg::Cbv {
            self.srv_table_len = self.total_len;
        }
    }
}

const PROMOTED_STAGE_SETS: usize = 64;
const PROMOTED_STAGE_WAYS: usize = 2;
const PROMOTED_STAGE_MAX_TABLES: usize = 4;
const PROMOTED_STAGE_MAX_ARGS: usize = 24;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PromotedStageEpoch {
    list_id: u64,
    refresh_epoch: u64,
    indirect_epoch: u64,
    stage_seq: u64,
    stage_moved: u64,
    texture_writes: u64,
    objects_emptied: u64,
    live_serial: u64,
    heap_key: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PromotedTableSnapshot {
    slot: u8,
    persistent: bool,
    persistent_idx: u32,
    table_addr: u64,
    /// Persistent tables have individual write epochs. Transient fills advance the cache generation.
    version: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PromotedStageArg {
    value: u64,
    param: u32,
    kind: Arg,
}

impl Default for PromotedStageArg {
    fn default() -> Self {
        Self { value: 0, param: 0, kind: Arg::Srv }
    }
}

#[derive(Clone, Default)]
struct PromotedStageEntry {
    generation: u32,
    promoted_srv_shifts: u32,
    stage_ptr: usize,
    pso_raw: usize,
    compute: bool,
    table_count: u8,
    srv_table_len: u8,
    total_len: u8,
    tables: [PromotedTableSnapshot; PROMOTED_STAGE_MAX_TABLES],
    args: [PromotedStageArg; PROMOTED_STAGE_MAX_ARGS],
}

impl PromotedStageEntry {
    #[inline]
    fn matches_tables(&self, roots: &[Root], table_slots: &[SlotTable]) -> bool {
        for snap in &self.tables[..usize::from(self.table_count)] {
            let Some(now) = snapshot_table_slot(roots, table_slots, snap.slot) else {
                return false;
            };
            if now != *snap {
                return false;
            }
        }
        true
    }
}

#[derive(Default)]
struct PromotedStageCache {
    epoch: PromotedStageEpoch,
    generation: u32,
    sets: Option<Box<[PromotedStageSet]>>,
}

#[derive(Clone, Default)]
struct PromotedStageSet {
    ways: [PromotedStageEntry; PROMOTED_STAGE_WAYS],
    // The other way is the eviction candidate. Never move a live entry.
    mru: u8,
}

#[inline]
fn promoted_stage_set(stage_ptr: usize) -> usize {
    const _: () = assert!(PROMOTED_STAGE_SETS.is_power_of_two());
    ((stage_ptr as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - PROMOTED_STAGE_SETS.trailing_zeros())) as usize
}

#[inline]
fn snapshot_table_slot(roots: &[Root], table_slots: &[SlotTable], slot: u8) -> Option<PromotedTableSnapshot> {
    let idx = usize::from(slot);
    let &Root::Table(table_addr) = roots.get(idx)? else {
        return None;
    };
    let st = table_slots.get(idx)?;
    if st.table != table_addr {
        return None;
    }
    match st.described {
        Described::Transient(_) => Some(PromotedTableSnapshot {
            slot,
            persistent: false,
            persistent_idx: 0,
            table_addr,
            version: 0,
        }),
        Described::Persistent(i) => Some(PromotedTableSnapshot {
            slot,
            persistent: true,
            persistent_idx: i,
            table_addr,
            version: crate::tablefill::writes(i),
        }),
        Described::None => None,
    }
}

fn collect_promoted_table_slots(
    stage: &crate::pipeline::host::Stage,
    roots: &[Root],
    table_slots: &[SlotTable],
) -> Option<([PromotedTableSnapshot; PROMOTED_STAGE_MAX_TABLES], u8)> {
    let mut out = [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES];
    let mut count = 0usize;
    let mut add = |slot: u8| -> bool {
        for snap in &out[..count] {
            if snap.slot == slot {
                return true;
            }
        }
        if count >= PROMOTED_STAGE_MAX_TABLES {
            return false;
        }
        let Some(snap) = snapshot_table_slot(roots, table_slots, slot) else {
            return false;
        };
        out[count] = snap;
        count += 1;
        true
    };
    for &(_, table_slot, _, _, _) in &stage.promoted_srvs {
        if !add(table_slot) {
            return None;
        }
    }
    for &(_, table_slot, _, _, _) in &stage.promoted_table_srvs {
        if !add(table_slot) {
            return None;
        }
    }
    if let Some(bundle) = &stage.promoted_bundle {
        for &(_, _, table_slot, _, _) in &bundle.entries {
            if !add(table_slot) {
                return None;
            }
        }
    }
    for &(table_slot, _, _) in &stage.promoted_cbvs {
        if !add(table_slot) {
            return None;
        }
    }
    Some((out, count as u8))
}

fn persistent_tables_unchanged(tables: &[PromotedTableSnapshot]) -> bool {
    tables
        .iter()
        .all(|snap| !snap.persistent || crate::tablefill::writes(snap.persistent_idx) == snap.version)
}

impl PromotedStageCache {
    /// Resolving even one earlier stage (or this stage's standing tables)
    /// can replace a staged view. Sample immediately before lookup.
    #[inline]
    fn begin_stage(&mut self, mut epoch: PromotedStageEpoch) -> PromotedStageEpoch {
        epoch.stage_moved = crate::descriptor::stage::moved();
        self.sync_epoch(epoch);
        epoch
    }

    #[inline]
    fn sync_epoch(&mut self, epoch: PromotedStageEpoch) {
        if self.epoch != epoch || self.generation == 0 {
            self.epoch = epoch;
            self.bump_generation();
        }
    }

    #[inline]
    fn invalidate(&mut self) {
        self.epoch = PromotedStageEpoch::default();
        self.bump_generation();
    }

    #[inline]
    fn bump_generation(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.generation = 1;
            if let Some(sets) = self.sets.as_mut() {
                for set in sets.iter_mut() {
                    for way in &mut set.ways {
                        way.generation = 0;
                    }
                }
            }
        }
    }

    #[inline]
    fn lookup(
        &mut self,
        stage_ptr: usize,
        pso_raw: usize,
        compute: bool,
        roots: &[Root],
        table_slots: &[SlotTable],
    ) -> Option<(usize, usize)> {
        let sets = self.sets.as_mut()?;
        let set_idx = promoted_stage_set(stage_ptr);
        let set = &mut sets[set_idx];
        let generation = self.generation;
        for (way_idx, entry) in set.ways.iter().enumerate() {
            if entry.generation == generation
                && entry.stage_ptr == stage_ptr
                && entry.pso_raw == pso_raw
                && entry.compute == compute
                && entry.matches_tables(roots, table_slots)
            {
                set.mru = way_idx as u8;
                return Some((set_idx, way_idx));
            }
        }
        None
    }

    #[inline]
    fn entry(&self, set_idx: usize, way_idx: usize) -> &PromotedStageEntry {
        &self.sets.as_ref().expect("lookup hit guarantees sets")[set_idx].ways[way_idx]
    }

    /// Cache what a stage resolved, unless one of its arguments was not
    /// steady or something the snapshot depends on changed while resolving.
    /// Returns whether an entry was inserted.
    fn finish(
        &mut self,
        pending: &PendingStage,
        promoted_srv_shifts: u32,
        stage_ptr: usize,
        pso_raw: usize,
        compute: bool,
        texture_writes_now: u64,
        stage_moved_now: u64,
    ) -> bool {
        let tables = &pending.tables[..usize::from(pending.table_count)];
        if !pending.all_steady
            || texture_writes_now != pending.epoch.texture_writes
            || stage_moved_now != pending.epoch.stage_moved
            || !persistent_tables_unchanged(tables)
        {
            return false;
        }
        self.sync_epoch(pending.epoch);
        let sets = self.sets.get_or_insert_with(|| {
            vec![PromotedStageSet::default(); PROMOTED_STAGE_SETS].into_boxed_slice()
        });
        let set = &mut sets[promoted_stage_set(stage_ptr)];
        let generation = self.generation;
        let matching = set.ways.iter().position(|entry| {
            entry.generation == generation
                && entry.stage_ptr == stage_ptr
                && entry.pso_raw == pso_raw
                && entry.compute == compute
                && entry.table_count == pending.table_count
                && entry.tables[..tables.len()] == *tables
        });
        let way_idx = matching
            .or_else(|| set.ways.iter().position(|entry| entry.generation != generation))
            .unwrap_or_else(|| usize::from(set.mru ^ 1));
        let dst = &mut set.ways[way_idx];
        dst.generation = generation;
        dst.promoted_srv_shifts = promoted_srv_shifts;
        dst.stage_ptr = stage_ptr;
        dst.pso_raw = pso_raw;
        dst.compute = compute;
        dst.table_count = pending.table_count;
        dst.srv_table_len = pending.srv_table_len;
        dst.total_len = pending.total_len;
        // Only these prefixes are read on replay. Leave the old tails alone.
        dst.tables[..tables.len()].copy_from_slice(tables);
        let total = usize::from(pending.total_len);
        dst.args[..total].copy_from_slice(&pending.args[..total]);
        set.mru = way_idx as u8;
        true
    }
}

fn promoted_stage_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_PROMOTED_STAGE_CACHE"))
}

/// Epochs invalidate snapshots. Only writes to the bytes being copied
/// affect where a replacement snapshot can be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PromotedSource {
    Cpu,
    Flight,
    Card,
}

impl PromotedSource {
    fn shadow<T>(self, find: impl FnOnce() -> Lookup<T>) -> Lookup<T> {
        match self {
            Self::Cpu => Ok(None),
            // Flights include readbacks without a shadow. Submission orders
            // Step::Fill after they land. Preserve actual upload failures.
            Self::Flight => find(),
            // A same-list GpuWrite retains its shadow, but a wider view
            // may lack a covering copy. A CPU fill would precede the write.
            Self::Card => find()?.map(Some).ok_or(UploadUnavailable),
        }
    }
}

fn promoted_source(
    address: usize,
    len: usize,
    same_list: bool,
    flights_write: impl FnOnce(usize, usize) -> bool,
) -> PromotedSource {
    if same_list {
        PromotedSource::Card
    } else if flights_write(address, address.saturating_add(len)) {
        PromotedSource::Flight
    } else {
        PromotedSource::Cpu
    }
}

fn promoted_mirror_source(list: &HostList, address: u64, len: u64) -> PromotedSource {
    let (address, len) = (address as usize, len as usize);
    promoted_source(address, len, list.defers_gpu_write(address, len), |from, to| {
        crate::host::late() && crate::host::flights_write(from, to)
    })
}

#[test]
fn descriptor_tails_are_disjoint_and_heap_local() {
    let mut slots = SingleSlots { heap: 7, remaining: 20..28 };
    assert_eq!(slots.run(3, 2), None);
    assert_eq!(slots.run(7, 9), None);
    assert_eq!(slots.run(7, 6), Some(20));
    assert_eq!(slots.take(7), Some(26));
    assert_eq!(slots.run(7, 2), None);
    assert_eq!(slots.run(7, 1), Some(27));
    assert_eq!(slots.take(7), None);
}

impl SingleSlots {
    fn run(&mut self, heap: usize, n: u32) -> Option<u32> {
        if self.heap != heap || n == 0 || self.remaining.len() < n as usize {
            return None;
        }
        let first = self.remaining.start;
        self.remaining.start += n;
        Some(first)
    }

    fn take(&mut self, heap: usize) -> Option<u32> {
        if self.heap != heap {
            *self = Self::default();
            return None;
        }
        self.remaining.next()
    }
}

/// Minimum and maximum `u32` word counts reserved per [`PlaceSlab`] refill
/// (1 KiB up to 8 KiB, exact multiples of 16 bytes and 256 bytes).
const PLACE_SLAB_MIN_WORDS: usize = 256;
const PLACE_SLAB_MAX_WORDS: usize = 2048;

enum PlaceRequest {
    Table(usize),
    // A new slab could leave too little room for the remaining tables
    // in this chunk. Use an existing slab or reserve the exact size.
    Converge(usize),
}

/// Small per-list sub-allocator for [`State::place`]: carves 16-byte-aligned
/// word slices from a chunk-local slab reserved from `HostList::scratch_words`.
/// Eliminates per-call `HostList::scratch` mutex locks, prevents 256-byte
/// interleaving gaps against `scratch_view`, and keeps table lists packed in
/// one chunk to avoid cross-chunk copies.
#[derive(Clone, Copy)]
struct PlaceSlab {
    /// Host list ID (`HostList::id`) owning `chunk` and `latest_chunk`.
    list: u64,
    /// Chunk holding the active slab (`0` if none).
    chunk: usize,
    /// Most recent chunk returned by `HostList::scratch_words` on `list`.
    latest_chunk: usize,
    /// Current 16-byte-aligned byte offset within `chunk`.
    offset: u64,
    /// Mapped CPU pointer at `offset` within `chunk`.
    ptr: *mut u32,
    /// Remaining `u32` words in the active slab (always a multiple of 4).
    rem: usize,
    /// Number of slabs reserved on `list` so far (for geometric sizing).
    refills: u32,
}

impl Default for PlaceSlab {
    fn default() -> Self {
        Self {
            list: 0,
            chunk: 0,
            latest_chunk: 0,
            offset: 0,
            ptr: std::ptr::null_mut(),
            rem: 0,
            refills: 0,
        }
    }
}

// SAFETY: `ptr` points into the current `HostList`'s mapped upload scratch
// chunk, which remains mapped until `HostList::clear`/`Drop` (never while
// `State` records or translates into `list`). `list` ID guards against stale
// reuse across cuts or resets, and `clear()`/`tables_done()`/`replay()` reset
// the slab explicitly.
unsafe impl Send for PlaceSlab {}

impl PlaceSlab {
    #[inline]
    fn align_words(n: usize) -> Option<usize> {
        n.max(1).checked_next_multiple_of(4)
    }

    #[inline]
    fn clear(&mut self) {
        *self = Self::default();
    }

    /// Drops any remaining tail in the active slab while keeping `list`,
    /// `refills`, and `latest_chunk` intact (used before cross-chunk copies
    /// when `target` is already on a newer chunk).
    #[inline]
    fn retire(&mut self) {
        self.chunk = 0;
        self.offset = 0;
        self.rem = 0;
        self.ptr = std::ptr::null_mut();
    }

    #[inline]
    fn has_room(&self, list: u64, aligned: usize) -> bool {
        self.list == list && self.chunk != 0 && self.rem >= aligned
    }

    #[inline]
    fn next_slab_words(&self, list: u64) -> usize {
        let refills = if self.list == list { self.refills } else { 0 };
        (PLACE_SLAB_MIN_WORDS << refills.min(3)).min(PLACE_SLAB_MAX_WORDS)
    }

    #[inline]
    fn active_for(&self, list: u64) -> (usize, usize, usize) {
        if self.list == list {
            (self.chunk, self.rem, self.latest_chunk)
        } else {
            (0, 0, 0)
        }
    }

    #[inline]
    fn take_unchecked(&mut self, aligned: usize) -> (usize, u64, *mut u32) {
        debug_assert!(self.rem >= aligned);
        debug_assert!(aligned.is_multiple_of(4));
        let chunk = self.chunk;
        let offset = self.offset;
        let ptr = self.ptr;
        // SAFETY: `self.ptr` points into a live mapped region with at least
        // `self.rem >= aligned` `u32` words remaining.
        self.ptr = unsafe { ptr.add(aligned) };
        self.offset += aligned as u64 * 4;
        self.rem -= aligned;
        (chunk, offset, ptr)
    }

    #[inline]
    fn install(&mut self, list: u64, chunk: usize, offset: u64, ptr: *mut u32, slab_words: usize, used_words: usize) {
        debug_assert!(used_words <= slab_words);
        debug_assert!(offset.is_multiple_of(16));
        debug_assert!(used_words.is_multiple_of(4));
        debug_assert!(slab_words.is_multiple_of(4));
        let refills = if self.list == list { self.refills.saturating_add(1) } else { 1 };
        let rem = slab_words - used_words;
        // SAFETY: `ptr` points to a contiguous mapped region of `slab_words`
        // `u32` words (`used_words <= slab_words`).
        let next_ptr = unsafe { ptr.add(used_words) };
        self.list = list;
        self.chunk = chunk;
        self.latest_chunk = chunk;
        self.offset = offset + used_words as u64 * 4;
        self.ptr = next_ptr;
        self.rem = rem;
        self.refills = refills;
    }

    #[inline]
    fn note_direct(&mut self, list: u64, chunk: usize) {
        if self.list != list {
            self.clear();
            self.list = list;
        }
        self.latest_chunk = chunk;
    }

    /// Core placement decision shared by [`State::place`] and CPU-only tests:
    /// tries the active slab when `(heap_key, chunk)` already has a view, else
    /// requests a geometric slab (with fallback to exact `n` on OOM) or direct
    /// allocation for oversized requests, ensures the view exists, and updates
    /// slab state.
    fn place_with<B>(
        &mut self,
        list: u64,
        request: PlaceRequest,
        mut alloc: impl FnMut(usize) -> Option<(B, usize, u64, *mut u32)>,
        mut view: impl FnMut(usize, Option<&B>) -> Option<()>,
    ) -> Option<(usize, u64, *mut u32)> {
        let (n, can_refill) = match request {
            PlaceRequest::Table(n) => (n, true),
            PlaceRequest::Converge(n) => (n, false),
        };
        let aligned = Self::align_words(n);
        if let Some(aligned) = aligned
            && self.has_room(list, aligned)
            && view(self.chunk, None).is_some()
        {
            return Some(self.take_unchecked(aligned));
        }
        let slab_words = self.next_slab_words(list);
        let use_slab = can_refill && aligned.is_some_and(|w| w <= slab_words / 2);
        let (allocated_words, (buffer, chunk, offset, ptr)) = if use_slab {
            if let Some(got) = alloc(slab_words) {
                (slab_words, got)
            } else {
                (0, alloc(n)?)
            }
        } else {
            (0, alloc(n)?)
        };
        view(chunk, Some(&buffer))?;
        if allocated_words != 0 {
            let aligned = aligned.unwrap();
            self.install(list, chunk, offset, ptr, allocated_words, aligned);
        } else {
            self.note_direct(list, chunk);
        }
        Some((chunk, offset, ptr))
    }
}

/// Picks the initial target chunk for converging a multi-chunk stage's table
/// lists into one scratch chunk with minimal copies and rounds:
/// 1. If the active slab chunk is already used by `starts`, has a view for this
///    heap, and fits all away words in one zero-lock round, target it.
/// 2. Else if the most recent `scratch_words` chunk (`latest_chunk`) is known,
///    target it: `HostList::scratch_words` advances strictly forward across
///    chunks, so targeting `latest_chunk` avoids copying tables already there
///    and converges older multi-chunk sets directly into `latest_chunk` in one
///    round without retiring an active slab on `latest_chunk`.
/// 3. Else prefer a `Source::Own` chunk when present, falling back to the chunk
///    holding the most words in `starts`.
fn choose_target_chunk(
    starts: &[Placed],
    has_own: bool,
    slab_chunk: usize,
    slab_rem: usize,
    slab_viewed: bool,
    latest_chunk: usize,
) -> usize {
    if starts.len() <= 1 || starts.iter().all(|p| p.chunk == starts[0].chunk) {
        return starts[0].chunk;
    }
    if slab_chunk != 0
        && slab_rem > 0
        && slab_viewed
        && starts.iter().any(|p| p.chunk == slab_chunk)
    {
        let away: usize = starts.iter().filter(|p| p.chunk != slab_chunk).map(|p| p.len).sum();
        if PlaceSlab::align_words(away).is_some_and(|w| w <= slab_rem) {
            return slab_chunk;
        }
    }
    if latest_chunk != 0 {
        return latest_chunk;
    }
    if has_own
        && let Some(own) = starts.iter().find(|p| matches!(p.source, Source::Own(_)))
    {
        return own.chunk;
    }
    let mut best_chunk = starts[0].chunk;
    let mut best_words = 0usize;
    for p in starts {
        let total: usize = starts.iter().filter(|q| q.chunk == p.chunk).map(|q| q.len).sum();
        if total > best_words {
            best_words = total;
            best_chunk = p.chunk;
        }
    }
    best_chunk
}

impl Scratch {
    fn clear(&mut self) {
        use crate::host::Reuse;
        let Scratch { values, made, addresses, constants, rtvs, tables } = self;
        values.reuse();
        made.reuse();
        addresses.reuse();
        constants.reuse();
        rtvs.reuse();
        if let Some(tables) = tables {
            tables.words.reuse();
            tables.starts.reuse();
            tables.selected.reuse();
            tables.twins.reuse();
            tables.viewed.reuse();
            tables.kinds.reuse();
            tables.snapshot.entries.reuse();
            tables.snapshot.halves.reuse();
        }
    }
}

/// Memory the list handed out for the CPU to write and the GPU to read at
/// the same address, the list's until its reset: ours, from our heap, not
/// title memory. A root view bound inside it shows the block's bytes as
/// they are when the list is submitted, in the host list's upload memory;
/// no copy of title memory is made for it.
struct UploadBlock {
    start: u64,
    len: u64,
    /// The upload buffer, offset and GPU address, made at the first bind
    /// and again after a cut. The buffer is also used by draw capture.
    copy: Option<(ID3D12Resource, u64, u64)>,
}

/// Root views bound inside a list's upload block, and their bytes, since
/// the last report.
#[cfg(feature = "diagnostics")]
static UPLOAD_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its lists and root views took, and what those slots
    /// show, are given back, not kept until the title resets the list.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        self.memo.clear();
        self.input_vertex = None;
        self.input_index = None;
        self.input_copies.clear();
        // The staged slots its lists named may be given back.
        self.live.end();
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("descriptor tables: a list ran again after they were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        self.held.clear();
        self.root_uav_slots.clear();
        // The lists name the slots given back: built again at their next
        // bind (the tables stay described).
        self.table_slots.iter_mut().flatten().for_each(SlotTable::reuse);
        for slot in &mut self.persistent_fast {
            if let Some(built) = slot.take() {
                self.built_pool.recycle(built);
            }
        }
        for (_, built) in self.persistent.drain() {
            self.built_pool.recycle(built);
        }
        crate::host::Reuse::reuse(&mut self.persistent);
        self.singles = SingleSlots::default();
        self.list_views.clear();
        self.byte_views.clear();
        self.own_cache_list = 0;
        self.own_table_cache.clear();
        self.cbv_cache_key = Default::default();
        self.cbv_gpu_cache.clear();
        self.const_raw_srv.clear();
        self.srv_cache_key = (0, 0, 0, 0);
        self.srv_gpu_cache.clear();
        self.fed_srv_pad_cache.clear();
        self.srv_pad_gpu_key = (0, 0, 0, 0, 0);
        self.srv_pad_gpu_cache.clear();
        self.fed_pad_gpu_cache.clear();
        self.fed_table_srv_cache.clear();
        self.table_srv_cache_key = Default::default();
        self.table_srv_slot_cache.clear();
        self.placeholder_slots.clear();
        self.placeholder_epoch = 0;
        self.null_shape_slots.clear();
        self.bundle_cache.clear();
        self.bundle_slots = SingleSlots::default();
        self.promoted_stage_cache.invalidate();
        self.promoted_records.clear();
        self.last_list_view = (0, 0, 0);
        self.place_slab.clear();
        self.tables_gone = true;
    }
}

/// A view table's list of host view slots ([`State::table_lists`]): a word
/// per slot of the table, the slot its entry's record names
/// ([`State::list_entry`]) for an entry its layout names and the null slot
/// for one it does not (the title does not write such a slot: it holds the
/// page's earlier bytes). Built once at the first draw or dispatch
/// that reads the table, from its description (`crate::tablefill`): a
/// transient table is not written after its fill, so a later bind finds
/// the list where it lies and reads nothing of the table.
///
/// The list stands in the part of the title's list it was built in
/// ([`State::replay`]), in the host list it was built for (its words lie in
/// that list's scratch memory and name the slots it holds), while the state
/// is live as it was then ([`State::live`]: the staged slots it names stay
/// what they show), for the view heap it names slots
/// of, and for a persistent table while nothing wrote into the table
/// (`crate::tablefill::writes`); otherwise it is built again.
///
/// The list's words are the table's: every stage that reads the table reads
/// them (or its own copy of them with some entries replaced,
/// [`State::stage_lists`]). Making an entry's memory readable is the
/// reading stage's work, done for the entries that stage names or selects
/// and no others (a table holds views its stages do not all read, and a
/// view with no steady answer is made readable at every use); an entry
/// named by its bytes' place has the list's read of the fed heap noted at
/// the build, whoever reads it ([`bytes_word`]). So each entry keeps whether that work is
/// owed ([`OWED`]): not done yet, or done with no steady answer (`readable`:
/// unordered access through a copy whose writes do not stay, a view the
/// title placed, a depth texture, unordered access to a texture), and how
/// long the work done stands ([`Lasts`], at [`LASTS_SHIFT`]). A bind does
/// it for the owed entries its stage reads, through the entry's view with
/// nothing taken ([`State::read_entry`]), and reads nothing else; with no
/// entry owed (`owed`), it reads no entry at all. Which those are it finds
/// without a look at the table's other entries: the owed entries are bits
/// by slot (`owing`), and so are the entries a stage names
/// (`TablePlan::named_bits`).
///
/// What undoes that work is an event of the host list, told by the counts
/// the state keeps: the list's bits of buffer views or of texture views
/// emptied ([`Seen`]), after which the work of the entries that lasts
/// until then ([`Lasts::Counts`]) is owed again; a write lock on a buffer
/// object opened, after which the work of the entries of buffer objects'
/// copies is ([`Lasts::Opening`]); and a staged view's slot that may have
/// moved (`stage::moved`), after which the entries are taken again by the
/// function that built them. An entry whose copy's card buffer is the
/// layer's ([`Lasts::List`]) owes nothing more while the list stands: the
/// host list holds the copy, which is all it needs of it.
///
/// A transient table is filled anew for nearly every draw, and most of a
/// fill's records are those of the fill before at the same root slot (the
/// title's flush fills a table whole when one of its slots was bound). So
/// where the list of the fill before would stand but for the new fill, the
/// new list is built from it ([`State::stand`]): an entry whose record's
/// 32 bytes are the ones its word was found from keeps its word, its owed
/// work and how long that lasts, exactly as in a list that stands. The
/// others are found as a build finds them; so is a constant view whose
/// place holds bytes taken when it was made (a copy on the card, scratch
/// memory): only constants the card reads in place are carried, since a
/// fill is at another point of the list than the fill before. A single
/// slot of the list's own is taken again for the same record, as at a walk
/// again. A list no word of which changed keeps its place too.
#[derive(Default)]
struct Built {
    /// It holds a list.
    made: bool,
    /// Where it stands: the part of the title's list, the host list
    /// ([`HostList::id`]), the state's serial in the order of lists
    /// ([`State::live`]), the view heap (`heap_key`), the persistent
    /// table's writes (else 0).
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    writes: u64,
    /// The counts its entries' words and work stand under.
    counts: Counts,
    /// The table's size in slots.
    count: u32,
    /// The entries its layout names, each its index in the table, its class
    /// (`crate::tablefill::CLASS_SHIFT`), how long its work done stands
    /// ([`Lasts`], at [`LASTS_SHIFT`]), whether its work is owed again at
    /// its next use ([`OWED`]) and what its word is ([`Own`], at
    /// [`OWN_SHIFT`]).
    entries: Vec<u32>,
    /// How many of `entries` are [`OWED`], and which, a bit by the entry's
    /// slot of the table.
    owed: u32,
    lasts_mask: u8,
    owing: Vec<u64>,
    /// By slot of the table, its entry's place in `entries` plus one (0: the
    /// layout names none there).
    at: Vec<u16>,
    /// The list: a word per slot, at least one.
    words: Vec<u32>,
    /// The slots whose word names bytes of the fed heap by their place
    /// ([`bytes_word`]): a stage whose program takes one as a slot alone
    /// reads a view of them at it, in a list of its own
    /// ([`State::stage_lists`]).
    bytes: Vec<u32>,
    /// Table slots whose non-heap view has a non-zero raw-buffer shift
    /// `(table_slot, shift >> 2)` (`1..=3` for shifts `4, 8, 12`). Empty for
    /// 99.9%+ of tables; packed into bits `28..29` only for shaders with
    /// `HostShader::packed_shifts`.
    shifted: Vec<(u32, u8)>,
    /// Where its words lie: the scratch chunk (its buffer, as a number) and
    /// the byte offset there.
    chunk: usize,
    offset: u64,
    /// A transient table's, for a build from the list of the fill before
    /// at this root slot ([`State::stand`]): whether a list stood here when
    /// the fill now bound was bound ([`State::set_table`]), the layout the
    /// list was built from, and by entry the 32 bytes of the record its
    /// word was found from (`[0; 4]` for none / past the heap's end).
    prior: bool,
    layout: u64,
    records: Vec<[u64; 4]>,
    /// The entries and the bytes' slots of the list before, while a build
    /// reads them (kept for their room).
    before: Vec<u32>,
    before_bytes: Vec<u32>,
    /// During the bind that built the list from the list before: the
    /// entries the build found anew, a bit by the entry's slot of the table
    /// (their work was done by the build; the carried ones' is owed work).
    found: Vec<u64>,
}

/// The counts a list's entries were walked under ([`Built`]):
/// `stage::moved`, and [`Seen`]'s of the bits of buffer views, of texture
/// views and of buffer objects' views emptied.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Counts {
    moved: u64,
    buffers: u64,
    textures: u64,
    objects: u64,
}

impl Counts {
    fn dirty_mask(self, now: Self) -> u8 {
        (u8::from(self.buffers != now.buffers) << (Lasts::Buffers as u8))
            | (u8::from(self.textures != now.textures) << (Lasts::Textures as u8))
            | (u8::from(self.objects != now.objects) << (Lasts::Opening as u8))
    }
}

/// The entries of a table a stage reads: those it names (`TablePlan::named`,
/// by entry, and as bits) and those a bind selects beside them (by a root
/// constant, or moved halves through), in order.
#[derive(Clone, Copy)]
struct Reads<'a> {
    named: &'a [Option<ResourceType>],
    bits: &'a [u64],
    picks: &'a [u32],
    /// Slots that need a view instead of a byte address. None means every slot.
    slot_bits: Option<&'a [u64]>,
}

impl Reads<'_> {
    fn names(&self, k: u32) -> bool {
        self.named.get(k as usize).is_some_and(Option::is_some)
    }

    fn has(&self, k: u32) -> bool {
        self.names(k) || self.picks.binary_search(&k).is_ok()
    }

    #[inline(always)]
    fn needs_byte_views(&self, bytes: &[u32]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let Some(slot_bits) = self.slot_bits else { return true };
        if slot_bits.is_empty() {
            return false;
        }
        bytes.iter().any(|&k| {
            let idx = k as usize / 64;
            let bit = 1u64 << (k % 64);
            slot_bits.get(idx).is_some_and(|w| w & bit != 0)
                && (self.bits.get(idx).is_some_and(|w| w & bit != 0) || self.picks.contains(&k))
        })
    }
}

/// The view table a root parameter has, as the title last bound it there:
/// its address, what describes it, and its list if it is a transient table
/// (a persistent table's is the state's, [`State::persistent`]).
///
/// `used`: the slot was set or its list built since its list was last
/// emptied ([`SlotTable::reuse`]): the empty at a list's end skips the
/// slots no bind of the list touched, whose lists, behind boxes of their
/// own, are empty already.
#[derive(Default)]
struct SlotTable {
    table: u64,
    described: Described,
    used: bool,
    built: Box<Built>,
}

impl SlotTable {
    /// Its list emptied ([`Built::reuse`]); nothing to do where it was not
    /// used since it was last emptied.
    fn reuse(&mut self) {
        if std::mem::take(&mut self.used) {
            self.built.reuse();
        }
    }

    fn forget(&mut self) {
        self.table = 0;
        self.described = Described::None;
        self.used = false;
        self.built.reuse();
    }
}

/// Max capacity kept per vector inside a [`Built`] across list resets.
const BUILT_KEEP_BYTES: usize = 4 << 10;
/// Max recycled boxes kept per idle [`State`].
const BUILT_POOL_MOST: usize = 16;
/// Max aggregate heap bytes retained across all pooled [`Built`] boxes in one [`State`].
const BUILT_POOL_BUDGET_BYTES: usize = 256 << 10;

fn vec_retained_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity().saturating_mul(std::mem::size_of::<T>())
}

fn reuse_built_vec<T>(v: &mut Vec<T>) {
    if vec_retained_bytes(v) > BUILT_KEEP_BYTES {
        *v = Vec::new();
    } else {
        v.clear();
    }
}

#[derive(Default)]
struct BuiltPool {
    items: Vec<Box<Built>>,
    bytes: usize,
}

impl BuiltPool {
    fn recycle(&mut self, mut b: Box<Built>) {
        b.reuse();
        let bytes = b.retained_bytes();
        if self.items.len() < BUILT_POOL_MOST && self.bytes.saturating_add(bytes) <= BUILT_POOL_BUDGET_BYTES {
            self.bytes += bytes;
            self.items.push(b);
        }
    }

    fn take(&mut self) -> Box<Built> {
        match self.items.pop() {
            Some(b) => {
                self.bytes = self.bytes.saturating_sub(b.retained_bytes());
                b
            }
            None => Box::default(),
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.items.len()
    }

    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Built {
    fn retained_bytes(&self) -> usize {
        vec_retained_bytes(&self.entries)
            + vec_retained_bytes(&self.owing)
            + vec_retained_bytes(&self.at)
            + vec_retained_bytes(&self.words)
            + vec_retained_bytes(&self.bytes)
            + vec_retained_bytes(&self.shifted)
            + vec_retained_bytes(&self.records)
            + vec_retained_bytes(&self.before)
            + vec_retained_bytes(&self.before_bytes)
            + vec_retained_bytes(&self.found)
    }

    /// Empties the list and drops oversized scratch vectors.
    fn reuse(&mut self) {
        self.made = false;
        self.prior = false;
        self.owed = 0;
        self.lasts_mask = 0;
        reuse_built_vec(&mut self.entries);
        reuse_built_vec(&mut self.owing);
        reuse_built_vec(&mut self.at);
        reuse_built_vec(&mut self.words);
        reuse_built_vec(&mut self.bytes);
        reuse_built_vec(&mut self.shifted);
        reuse_built_vec(&mut self.records);
        reuse_built_vec(&mut self.before);
        reuse_built_vec(&mut self.before_bytes);
        reuse_built_vec(&mut self.found);
    }
}

/// What an entry's word in a list is, for a walk again of the list
/// ([`State::list_entry`]): a staged view's slot or the null slot, found
/// again at every walk; or the list's own, which stands: a single slot
/// with a view of the entry's record made in it, a single slot with the
/// null view made for a view staging refused, the place of a constant
/// view's constants or of a view's bytes ([`bytes_word`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Own {
    None = 0,
    View = 1,
    Refused = 2,
    Place = 3,
    /// A temporary null for an unread entry whose upload failed.
    /// Its OWED bit forces a fresh descriptor when first selected.
    Deferred = 4,
}

const OWN_SHIFT: u32 = 29;
/// In an entry of [`Built::entries`]: making its memory readable is owed at
/// its next read by a stage ([`Built`]).
const OWED: u32 = 1 << 28;
/// In an entry of [`Built::entries`]: where its [`Lasts`] is (two bits).
const LASTS_SHIFT: u32 = 26;

/// How long the work of making an entry's memory readable stands in its
/// list ([`Built`], [`Seen`]): until the list's bits of the view's kind are
/// emptied (a mirrored copy, a texture); until a write
/// lock on a buffer object opens (a buffer object's copy, whose read under
/// an open lock the list must note, `crate::bufobj::opened`); while the
/// list stands (a copy whose card buffer is the layer's, held by the list;
/// a constant view's place; the null slot).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Lasts {
    Buffers = 0,
    Opening = 1,
    List = 2,
    Textures = 3,
}

impl Lasts {
    fn of(entry: u32) -> Lasts {
        match entry >> LASTS_SHIFT & 3 {
            1 => Lasts::Opening,
            2 => Lasts::List,
            3 => Lasts::Textures,
            _ => Lasts::Buffers,
        }
    }
}

impl Own {
    fn of(entry: u32) -> Own {
        match entry >> OWN_SHIFT {
            1 => Own::View,
            2 => Own::Refused,
            3 => Own::Place,
            4 => Own::Deferred,
            _ => Own::None,
        }
    }
}

/// An entry of a list ([`State::list_entry`]): its word, whether its
/// memory's work is owed again at its next use, how long the work done
/// stands, and what the word is.
struct Entry {
    word: u32,
    owed: bool,
    lasts: Lasts,
    own: Own,
}

impl Entry {
    /// The same record on a retake or a new fill, still not selected.
    /// Keep its owed bit even when a staged slot elsewhere moved. Trying
    /// again here could spend the last free slot on an unread view.
    #[inline]
    fn keep_deferred(read: bool, kept: Option<(Own, u32)>) -> Option<Self> {
        match kept {
            Some((Own::Deferred, word)) if !read => Self::unavailable(false, word),
            _ => None,
        }
    }

    #[cold]
    fn unavailable(read: bool, null: u32) -> Option<Self> {
        (!read).then_some(Self { word: null, owed: true, lasts: Lasts::List, own: Own::Deferred })
    }
}

/// Where a table's list is, for [`State::built_mut`]: in the root slot,
/// or the state's for a persistent table.
#[derive(Clone, Copy)]
enum At {
    Slot(u8),
    Persistent(u32),
}

/// Where a stage's bind reads a table's list ([`State::table_lists`]): the
/// root parameter, the list's words (the table's, or the stage's own: the
/// table's with unsigned twins in place, or longer than the table), and
/// where they lie.
struct Placed {
    slot: u8,
    source: Source,
    len: usize,
    chunk: usize,
    offset: u64,
}

#[derive(Clone, Copy)]
enum Source {
    Table(At),
    /// From this word of `Scratch::words` on.
    Own(usize),
}

/// The staged slots (`crate::descriptor::stage::numbered`) a draw state's
/// tables named in its host list, a bit each: named (the state's lists
/// named the slot since it was made live, [`State::live`]), and made
/// readable with nothing left to do at a later use in the list
/// ([`Steady`]). A slot named is the same view, of the same copy, while the
/// state stays live, so the bits are emptied when it is made live again (a
/// new serial); the made-readable bits also at another host list (a
/// reset, a cut). Within the list: the bits of a copy whose card buffer is
/// the layer's (`owned_read`, `owned_write`) stand, as the list holds the
/// copy; those of a buffer object's copy (`object_read`) are emptied when
/// a write lock on an object has opened since (`crate::bufobj::opened`,
/// looked at before a bind's first entry); those of the other buffer
/// views when the list's refreshes are emptied (a title copy,
/// `HostList::refresh_key`); the textures' when a texture of the list goes
/// from another use to one that writes it (`HostList::texture_writes`).
#[derive(Default)]
struct Seen {
    /// The state's serial in the order of lists the bits stand under.
    live: u64,
    list: u64,
    refresh: u64,
    textures: u64,
    /// `crate::bufobj::opened` as last looked at.
    opened: u64,
    named: Bits,
    /// Buffer views ready for a read, for unordered access; texture views
    /// ready for a read.
    read: Bits,
    write: Bits,
    texture: Bits,
    /// Buffer views of a copy whose card buffer is the layer's, held by the
    /// list: ready for a read, for any use (the fed heap's, whose shader
    /// writes stay in it).
    owned_read: Bits,
    owned_write: Bits,
    /// Buffer views of a buffer object's copy ready for a read.
    object_read: Bits,
    /// How often the buffer views' bits (`read`, `write`), the texture
    /// views' (`texture`) and the buffer objects' (`object_read`) were
    /// emptied, each with `named` too: while one stands, every bit of its
    /// kind set since stays set ([`Counts`]).
    buffers_emptied: u64,
    textures_emptied: u64,
    objects_emptied: u64,
}

/// What a later use of a view made readable needs in the same list
/// (`readable`'s answer): nothing until the list's refreshes are emptied, for
/// a read ([`Steady::Read`]) or any use ([`Steady::Any`]: a view of
/// nothing); nothing while the
/// list stands, for a read or (`writes`: the fed heap's) any use
/// ([`Steady::Held`]: a copy whose card buffer is the layer's, which the
/// list holds); nothing until a write lock on a buffer object opens, for a
/// read ([`Steady::Object`]); nothing until a texture of the list is
/// written, for a read ([`Steady::Texture`]).
#[derive(Clone, Copy)]
enum Steady {
    Read,
    Any,
    Held { writes: bool },
    Object,
    Texture,
}

impl Steady {
    fn lasts(self) -> Lasts {
        match self {
            Steady::Read | Steady::Any => Lasts::Buffers,
            Steady::Texture => Lasts::Textures,
            Steady::Held { .. } => Lasts::List,
            Steady::Object => Lasts::Opening,
        }
    }
}

impl Seen {
    fn clear(&mut self) {
        (self.live, self.list, self.refresh, self.textures) = (0, 0, 0, 0);
        self.named.clear();
        self.empty_list_bits();
    }

    /// Every made-readable bit, at another host list or serial.
    fn empty_list_bits(&mut self) {
        self.read.clear();
        self.write.clear();
        self.texture.clear();
        self.owned_read.clear();
        self.owned_write.clear();
        self.object_read.clear();
        self.buffers_emptied += 1;
        self.textures_emptied += 1;
        self.objects_emptied += 1;
    }

    /// Before a bind of `list`'s tables, the state live with serial `live`.
    fn begin(&mut self, list: &HostList, live: u64) {
        if self.live != live {
            self.clear();
            self.live = live;
        }
        let id = list.id();
        if self.list != id {
            self.list = id;
            self.empty_list_bits();
            self.refresh = list.refresh_key().1;
            self.textures = list.texture_writes();
        }
    }

    /// Whether slot `n`'s view was made readable for a use of `kind` in
    /// `list`, with nothing left to do now, and how long that stands;
    /// `texture`: it views a texture.
    fn ready(&mut self, list: &HostList, n: usize, kind: ResourceType, texture: bool) -> Option<Lasts> {
        if texture {
            (kind == ResourceType::Srv && {
                self.textures_now(list);
                self.texture.test(n)
            })
            .then_some(Lasts::Textures)
        } else if kind == ResourceType::Uav {
            if self.owned_write.test(n) {
                return Some(Lasts::List);
            }
            self.refreshes_now(list);
            self.write.test(n).then_some(Lasts::Buffers)
        } else {
            if self.owned_read.test(n) {
                return Some(Lasts::List);
            }
            if self.object_read.test(n) {
                return Some(Lasts::Opening);
            }
            self.refreshes_now(list);
            self.read.test(n).then_some(Lasts::Buffers)
        }
    }

    /// Slot `n`'s view was made readable in `list`, `steady` so.
    fn made_ready(&mut self, list: &HostList, n: usize, steady: Steady) {
        match steady {
            Steady::Held { writes } => {
                self.owned_read.set(n);
                if writes {
                    self.owned_write.set(n);
                }
            }
            Steady::Object => self.object_read.set(n),
            Steady::Read | Steady::Any => {
                self.refreshes_now(list);
                self.read.set(n);
                if matches!(steady, Steady::Any) {
                    // (A view of nothing is a texture view to `quick` too.)
                    self.textures_now(list);
                    self.write.set(n);
                    self.texture.set(n);
                }
            }
            Steady::Texture => {
                self.textures_now(list);
                self.texture.set(n);
            }
        }
    }

    fn refreshes_now(&mut self, list: &HostList) {
        let epoch = list.refresh_key().1;
        if epoch != self.refresh {
            self.refresh = epoch;
            self.read.clear();
            self.write.clear();
            self.buffers_emptied += 1;
        }
    }

    fn textures_now(&mut self, list: &HostList) {
        let writes = list.texture_writes();
        if writes != self.textures {
            self.textures = writes;
            self.texture.clear();
            self.textures_emptied += 1;
        }
    }

    /// Before a bind's first entry (and only then: an ask of a buffer
    /// object's copy at that bind saw every lock this count includes).
    fn objects_now(&mut self) {
        let opened = crate::bufobj::opened();
        if opened != self.opened {
            self.opened = opened;
            self.object_read.clear();
            self.objects_emptied += 1;
        }
    }
}

/// A staged entry of a list, for the report's counts (diagnostics builds):
/// its slot answered by the kept views' table, by the slot its record
/// carried, by the fallback (the binding thread's views of per-frame
/// memory, the views of placed memory kept by address), made now; the
/// list's first sight of the slot, a later one.
#[derive(Clone, Copy)]
enum Sight {
    Table,
    Carried,
    Fallback,
    Made,
    First,
    Repeat,
}

#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
fn count_view(sight: Sight) {
    #[cfg(feature = "diagnostics")]
    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SIGHTS + sight as usize, 1);
}

/// Bits by number, grown as set; emptied by the words set since.
#[derive(Default)]
struct Bits {
    words: Vec<u64>,
    set: Vec<u32>,
}

impl Bits {
    fn test(&self, n: usize) -> bool {
        self.words.get(n / 64).is_some_and(|w| w & 1 << (n % 64) != 0)
    }

    fn set(&mut self, n: usize) {
        let at = n / 64;
        if at >= self.words.len() {
            self.words.resize(at + 1, 0);
        }
        if self.words[at] == 0 {
            self.set.push(at as u32);
        }
        self.words[at] |= 1 << (n % 64);
    }

    fn clear(&mut self) {
        for at in self.set.drain(..) {
            self.words[at as usize] = 0;
        }
    }
}

/// Single dynamic slots a list takes at a time (`State::single`).
const SINGLES_AT_ONCE: u32 = 16;

/// The most entries a table's list has: a selected entry past it (an index
/// from a root constant) is not written.
const LIST_MOST: u32 = 1 << 14;

/// How many of the entries of `table`, a handle that lies in `heap`
/// ([`crate::descriptor::Heap::index`]), lie in the heap: the first so
/// many. Entry k, at `table` + 32·k, is at or past the heap's start as
/// `table` is, so it lies in the heap exactly when it is below the heap's
/// end ([`crate::descriptor::Heap::end`]): when k < ceil((end − table) / 32).
/// Found once for a table, so that no entry's test divides; past these, an
/// entry has no record (`State::list_entry` names the null slot).
fn entries_in(heap: &crate::descriptor::Heap, table: u64) -> u32 {
    u32::try_from(heap.end().saturating_sub(table).div_ceil(32)).unwrap_or(u32::MAX)
}

/// A table's constant view of `size` bytes at `address` inside a piece
/// (`crate::pieces`), not on 256 bytes of its buffer: where no program was
/// declared to write the piece, its bytes are its system copy's, read into
/// the list's scratch memory now, and the view reads them there. A piece's
/// system copy is final while the piece lives (a placed buffer's from its
/// place to its release; a vertex copy is not filled again after a bind).
/// None where a program was declared to write it (the card's bytes are not
/// the system copy's) or with no scratch memory: the copy on the card is
/// kept.
#[inline]
fn inc_constants_in_place() {
    if cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::DEBUG) {
        crate::host::CONSTANTS_IN_PLACE.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn inc_card_constants(idx: usize) {
    if cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::DEBUG) {
        crate::host::CARD_CONSTANTS[idx].fetch_add(1, Ordering::Relaxed);
    }
}

fn piece_constants(list: &HostList, address: u64, size: u32) -> Option<Constants> {
    let Some(from) = crate::pieces::readable_unwritten(address, u64::from(size), crate::pieces::Reader::Constants) else {
        inc_card_constants(10);
        return None;
    };
    let Some((buffer, offset, _, to)) = list.scratch_view(u64::from(size)) else {
        inc_card_constants(11);
        return None;
    };
    // SAFETY: `size` bytes of the list's scratch memory, which it holds
    // until its reset.
    let into = unsafe { std::slice::from_raw_parts_mut(to, size as usize) };
    if !crate::host::read_title(from as *const u8, into) {
        return None;
    }
    Some(Constants::At(buffer.to_owned(), offset))
}

/// Where a draw reads the constants of a table's constant view
/// ([`table_constants`]).
enum Constants {
    /// In the heap view (`HostHeap::heap_view`), at this offset in units of
    /// 16 bytes: the card reads the fed heap's bytes where they are.
    InHeap(u32),
    /// At this byte of a buffer of the host's, on 256 bytes with room for
    /// the view: a raw view is made of them at a slot of the list's own.
    At(ID3D12Resource, u64),
}

/// Where a table's constant view of `size` bytes at `address` reads its
/// constants for a draw of `list`: in the heap view of `host`, the title's
/// graphics heap fed in the card's memory; the copy on the card where
/// flights write them; the host copy of memory the GPU owns (inside a
/// piece, off 256 bytes: the list's scratch memory, filled now from the
/// piece's system copy); else the list's scratch memory, filled
/// when it is submitted (none without scratch memory).
fn hold_fed_once(
    fed_held: &mut (u64, usize),
    list: &HostList,
    copy: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
    who: Who,
) {
    #[cfg(feature = "diagnostics")]
    {
        let _ = fed_held;
        copy.refresh(list, address, len, Ask::sized(who, len));
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let key = (list.id(), std::sync::Arc::as_ptr(copy) as usize);
        if *fed_held != key {
            copy.refresh(list, address, len, Ask::sized(who, len));
            *fed_held = key;
        }
    }
}

fn table_constants(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    memo: &mut Memo,
    fed_held: &mut (u64, usize),
    address: u64,
    size: u32,
) -> Lookup<Constants> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    // Fed in the card's memory (`crate::heapfeed`): read where it is, at its
    // offset in the heap view. Its bytes are complete before the list is
    // closed (announced before, and the list's submission goes behind their
    // copies). The ask for its refresh moves no bytes: the submission reads
    // it as the list's read of that memory.
    if crate::heapfeed::holds(address, u64::from(size))
        && let Some(shadow) = memo.find_ref(address, u64::from(size), Asker::Constants)?
        && shadow.fed()
    {
        if let Some(units) = host.heap_view(address, size) {
            hold_fed_once(fed_held, list, shadow, address, u64::from(size), Who::TableCbv);
            inc_constants_in_place();
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OFF_256, u64::from(!address.is_multiple_of(256)));
            return Ok(Some(Constants::InHeap(units)));
        }
        // No heap view: on 256 bytes with the view's room, bound in the card
        // buffer where it is, as a root view is; else filled from title
        // memory below.
        if shadow.room(address) >= u64::from(size).next_multiple_of(256)
            && let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            hold_fed_once(fed_held, list, shadow, address, u64::from(size), Who::TableCbv);
            return Ok(Some(Constants::At(shadow.buffer.clone(), offset)));
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::CONSTANTS_NOT_VIEWED, 1);
    }
    // Memory whose bytes are in a buffer on the card (what flights' shaders
    // write, or memory the GPU owns): read there. On 256 bytes with the
    // view's room they are read where they are, as the console reads them
    // and as a root view is (`root_view`): the title's barriers order the
    // read behind the write. Elsewhere the bytes are copied on the card
    // into the list's constants buffer, a copy between two transitions
    // behind a wait for every earlier store; or, inside a piece no program
    // writes, read on the CPU from its system copy.
    let on_card = |shadow: &std::sync::Arc<crate::shadow::Shadow>, which: usize| {
        shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
        let gpu = shadow.gpu(address);
        let reason = if !gpu.is_multiple_of(256) {
            if address.is_multiple_of(256) {
                inc_card_constants(7);
            }
            // Inside a piece: its system copy's bytes, read on the CPU with
            // no copy on the card where no program writes the piece
            // ([`piece_constants`]).
            if shadow.pieces_buffer() {
                inc_card_constants(8);
                if let Some(at) = piece_constants(list, address, size) {
                    inc_card_constants(9);
                    return Some(at);
                }
            }
            inc_card_constants(which + 1);
            "not on 256 bytes of the host buffer"
        } else if shadow.room(address) < u64::from(size).next_multiple_of(256) {
            inc_card_constants(which + 2);
            "no room for the view in the host buffer"
        } else if let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256)) {
            inc_card_constants(which);
            return Some(Constants::At(shadow.buffer.clone(), offset));
        } else {
            "not on 256 bytes of the host buffer's own bytes"
        };
        // The first copies in each 64 KiB of title memory, named: what the
        // title keeps there says what would let the view be bound.
        thread_local! {
            static RECENT: [std::cell::Cell<Option<u64>>; 32] = const { [const { std::cell::Cell::new(None) }; 32] };
        }
        static NAMED_FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        static NAMED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        let key = address >> 16;
        if !NAMED_FULL.load(Ordering::Relaxed)
            && RECENT.with(|recent| {
                let index = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 59) as usize;
                recent[index].replace(Some(key)) != Some(key)
            })
        {
            let first = {
                let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
                let first = named.len() < 32 && !named.contains(&key);
                if first {
                    named.push(key);
                    if named.len() == 32 {
                        NAMED_FULL.store(true, Ordering::Relaxed);
                    }
                }
                first
            };
            if first {
                let (start, len) = shadow.span();
                tracing::debug!(
                    "constant view: copied on the card ({reason}): title {address:#x}, {size} bytes, {:#x} bytes into \
                     the copy of {start:#x}+{len:#x}",
                    address - start,
                );
            }
        }
        list.card_constants_at(shadow, address, u64::from(size)).map(|(buffer, at)| Constants::At(buffer, at))
    };
    if crate::host::late()
        && crate::host::flights_write(address as usize, address as usize + size as usize)
        && let Some(shadow) = memo.find_ref(address, u64::from(size), Asker::Constants)?
        && !shadow.writes_stay()
        && crate::host::flights_write_only(shadow, address as usize, address as usize + size as usize)
        && let Some(at) = on_card(shadow, 0)
    {
        return Ok(Some(at));
    }
    if (crate::regions::owned(address as usize, size as usize) || crate::pieces::holds(address, u64::from(size)))
        && let Some(shadow) = memo.find_ref(address, u64::from(size), Asker::Constants)?
        && shadow.owned()
        && let Some(at) = on_card(shadow, 3)
    {
        return Ok(Some(at));
    }
    if crate::regions::touches_owned(address as usize, size as usize) {
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, size as usize);
    }
    let Some((buffer, offset, _, to)) = list.scratch_view(u64::from(size)) else {
        return Ok(None);
    };
    list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
    #[cfg(feature = "diagnostics")]
    drawstat::add(drawstat::CONSTANTS_FILLED, 1);
    Ok(Some(Constants::At(buffer.to_owned(), offset)))
}

/// Diagnostics: the hash of the program of `pipeline` translated as `t`.
#[cfg(feature = "diagnostics")]
fn program_of(pipeline: usize, t: &crate::pipeline::Translated) -> String {
    crate::pipeline::peek_host_pipeline(pipeline as This)
        .and_then(|p| p.stages.iter().find(|s| std::ptr::eq(s.translated(), t)))
        .map_or_else(|| "?".to_owned(), |s| s.shader.hash.to_string())
}

/// Cache-line-padded per-thread counter shards so concurrent `larp-list-*`
/// worker threads never ping-pong a shared cache line on every draw/dispatch.
const DRAW_COUNTER_SHARDS: usize = 16;

#[repr(align(128))]
struct DrawCounterShard {
    drawn: AtomicU64,
    dispatched: AtomicU64,
    #[cfg(feature = "diagnostics")]
    failures: [[AtomicU64; 4]; 2],
}

impl DrawCounterShard {
    const fn new() -> Self {
        Self {
            drawn: AtomicU64::new(0),
            dispatched: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            failures: [const { [const { AtomicU64::new(0) }; 4] }; 2],
        }
    }

    #[cfg(feature = "diagnostics")]
    fn failed(&self, path: PrepPath, step: PrepFailure) {
        self.failures[path as usize][step as usize].fetch_add(1, Ordering::Relaxed);
    }
}

static DRAW_COUNTERS: [DrawCounterShard; DRAW_COUNTER_SHARDS] = [const { DrawCounterShard::new() }; DRAW_COUNTER_SHARDS];

#[inline]
fn my_counter_shard() -> &'static DrawCounterShard {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static IDX: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    }
    let idx = IDX.with(|c| {
        let mut v = c.get();
        if v == usize::MAX {
            v = NEXT.fetch_add(1, Ordering::Relaxed) & (DRAW_COUNTER_SHARDS - 1);
            c.set(v);
        }
        v
    });
    &DRAW_COUNTERS[idx]
}

#[inline]
fn inc_drawn() {
    my_counter_shard().drawn.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn inc_dispatched() {
    my_counter_shard().dispatched.fetch_add(1, Ordering::Relaxed);
}

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAW_COUNTERS.iter().map(|s| s.drawn.load(Ordering::Relaxed)).sum()
}

/// The present thread classifies each frame once for capture and HDR.
/// Only the timestamp crosses to the settings thread. Zero means no world,
/// so a run starting at the epoch is stored as 1.
struct WorldDraws {
    last: AtomicU64,
    since_ms: AtomicU64,
    epoch: std::sync::OnceLock<std::time::Instant>,
}

impl WorldDraws {
    const fn new() -> Self {
        Self {
            last: AtomicU64::new(0),
            since_ms: AtomicU64::new(0),
            epoch: std::sync::OnceLock::new(),
        }
    }

    fn presented(&self, drawn: u64) -> bool {
        let frame_draws = drawn.saturating_sub(self.last.swap(drawn, Ordering::Relaxed));
        let world = frame_draws >= 500;
        if world != (self.since_ms.load(Ordering::Relaxed) != 0) {
            let stamp = if world {
                self.epoch.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
            } else {
                0
            };
            self.since_ms.store(stamp, Ordering::Release);
        }
        world
    }

    fn elapsed(&self) -> Option<std::time::Duration> {
        let start = self.since_ms.load(Ordering::Acquire).checked_sub(1)?;
        Some(self.epoch.get()?.elapsed().saturating_sub(std::time::Duration::from_millis(start)))
    }
}

static WORLD: WorldDraws = WorldDraws::new();

/// Whether the latest present followed at least 500 host draws.
pub(crate) fn presented(drawn: u64) -> bool {
    WORLD.presented(drawn)
}

/// How long the title has drawn its world continuously, excluding menus and loading.
pub fn world_drawn_for() -> Option<std::time::Duration> {
    WORLD.elapsed()
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static FRAME_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
const FRAME_LIMIT: usize = 256;

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let traces = std::mem::take(&mut *frame);
    FRAME_LEN.store(0, Ordering::Release);
    traces
}

/// Count at the failed step, since a missing pipeline can finish before
/// note_drop checks it. These observations overlap the detailed reasons.
/// Skip/builder exits and list-level indirect rejections are not observed.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum PrepPath {
    Direct,
    Indirect,
}

#[cfg(feature = "diagnostics")]
enum PrepFailure {
    Pipeline,
    Bind,
    Geometry,
    /// Direct graphics kind/rectangle rejection, or indirect checks before binding.
    Setup,
}

#[cfg(feature = "diagnostics")]
impl PrepPath {
    fn take(self, shards: &[DrawCounterShard]) -> [u64; 4] {
        std::array::from_fn(|step| {
            shards.iter().map(|s| s.failures[self as usize][step].swap(0, Ordering::Relaxed)).sum()
        })
    }
}

/// Direct draws, mesh dispatches and dispatches counted as dropped since
/// the last call. The stage counters also observe indirect execution.
pub(crate) fn take_dropped() -> u64 {
    let dropped = DROPPED.swap(0, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    {
        let direct = PrepPath::Direct.take(&DRAW_COUNTERS);
        let indirect = PrepPath::Indirect.take(&DRAW_COUNTERS);
        if direct != [0; 4] || indirect != [0; 4] {
            let [direct_pipeline, direct_bind, direct_geometry, direct_setup] = direct;
            let [indirect_pipeline, indirect_bind, indirect_geometry, indirect_setup] = indirect;
            tracing::debug!(
                direct_pipeline, direct_bind, direct_geometry, direct_setup,
                indirect_pipeline, indirect_bind, indirect_geometry, indirect_setup,
                "draw preparation: observed failures this interval"
            );
        }
    }
    dropped
}

/// Draws and dispatches dropped since the last [`take_dropped`].
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// A root UAV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Draws that recorded their vertex buffers or index buffer on the host
/// list, and draws that found both as recorded ([`State::input_buffers`]).
#[cfg(feature = "diagnostics")]
static INPUT_SETS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The diagnostics report's line of [`INPUT_SETS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn input_report(frames: f64) {
    let n = |k: usize| INPUT_SETS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::debug!(
        "vertex and index buffers per frame: draws that recorded them on their host list {:.0}, draws that found them as \
         recorded {:.0}",
        n(0),
        n(1)
    );
}
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Buffer views the pass looked at, and the host copies it refreshed.
pub(crate) static HEAP_PASS_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Of the views looked at, by what named them: the slot was written; a
/// release ended its view; the host copies of its memory changed; a pass
/// over every slot (a heap's first, or after more releases or changes than
/// their logs keep); in a diagnostics build, the sweep's share
/// (`SWEEP_PASSES`).
pub(crate) static HEAP_PASS_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// What the sweep's looks found that none of the events had named
/// ([`Picks::unheard`]): a view that had ended; a view whose memory has no
/// copy any more; a copy where there was none; another copy; another range
/// of the same copy. While these stay 0 the events name every slot whose
/// answer changes, and the sweep finds nothing.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SWEEP_FOUND: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Passes in which the sweep comes round to every buffer view of the heap
/// once.
#[cfg(feature = "diagnostics")]
const SWEEP_PASSES: usize = 16;

/// What the pass over the buffer views shaders pick by index
/// ([`State::heap_buffers`]) keeps of a title slot from pass to pass.
struct Picked<T = crate::shadow::Shadow> {
    /// The host copy the slot's view reads and the range `[from, to)` it
    /// reads there; none while its memory has no copy.
    copy: Option<(std::sync::Arc<T>, u64, u64)>,
    /// The title memory whose host copies decide `copy`
    /// (`descriptor::host::buffer_copy_watched`).
    watch: (u64, u64),
    /// The view table's entry the slot's record names, if it names one.
    entry: Option<u32>,
}

impl<T> Picked<T> {
    fn same(&self, other: &Self) -> bool {
        self.entry == other.entry
            && self.watch == other.watch
            && match (&self.copy, &other.copy) {
                (None, None) => true,
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(&a.0, &b.0) && a.1 == b.1 && a.2 == b.2,
                _ => false,
            }
    }
}

/// Seven sorted IDs fit in the watch itself (32 bytes on x64). Use a
/// contiguous list for moderate sharing and bound its shifts to 64 IDs.
/// Only widely shared ranges need a tree for logarithmic updates.
enum WatchSlots {
    Inline { slots: [u32; 7], len: u8 },
    Shared(Vec<u32>),
    Tree(std::collections::BTreeSet<u32>),
}

impl WatchSlots {
    fn new(slot: u32) -> Self {
        Self::Inline { slots: [slot; 7], len: 1 }
    }

    fn insert(&mut self, slot: u32) {
        match self {
            Self::Inline { slots, len } => {
                let n = usize::from(*len);
                let i = if n != 0 && slot > slots[n - 1] {
                    n
                } else {
                    let Err(i) = slots[..n].binary_search(&slot) else {
                        return;
                    };
                    i
                };
                if n < slots.len() {
                    slots.copy_within(i..n, i + 1);
                    slots[i] = slot;
                    *len += 1;
                } else {
                    let mut shared = Vec::with_capacity(8);
                    shared.extend_from_slice(slots);
                    shared.insert(i, slot);
                    *self = Self::Shared(shared);
                }
            }
            Self::Shared(slots) => {
                if slots.len() < 64 && slot > *slots.last().unwrap() {
                    slots.push(slot);
                    return;
                }
                let Err(i) = slots.binary_search(&slot) else {
                    return;
                };
                if slots.len() < 64 {
                    slots.insert(i, slot);
                } else {
                    let mut tree: std::collections::BTreeSet<_> =
                        std::mem::take(slots).into_iter().collect();
                    tree.insert(slot);
                    *self = Self::Tree(tree);
                }
            }
            Self::Tree(tree) => {
                tree.insert(slot);
            }
        }
    }

    /// Returns true when the watch has lost its last slot.
    fn remove(&mut self, slot: u32) -> bool {
        match self {
            Self::Inline { slots, len } => {
                let n = usize::from(*len);
                if let Ok(i) = slots[..n].binary_search(&slot) {
                    slots.copy_within(i + 1..n, i);
                    *len -= 1;
                }
                *len == 0
            }
            Self::Shared(slots) => {
                if slots[0] == slot {
                    slots.remove(0);
                } else if let Ok(i) = slots.binary_search(&slot) {
                    slots.remove(i);
                }
                if slots.len() == 1 {
                    *self = Self::new(slots[0]);
                }
                false
            }
            Self::Tree(tree) => {
                tree.remove(&slot);
                // Leave room between promotion and demotion so edits around
                // the inline limit don't repeatedly allocate the tree.
                if tree.len() == 1 {
                    *self = Self::new(*tree.first().unwrap());
                    return false;
                }
                tree.is_empty()
            }
        }
    }

    #[inline]
    fn append_to(&self, out: &mut Vec<u32>) {
        match self {
            Self::Inline { slots, len } => out.extend_from_slice(&slots[..usize::from(*len)]),
            Self::Shared(slots) => out.extend_from_slice(slots),
            Self::Tree(tree) => {
                out.reserve(tree.len());
                tree.iter().for_each(|&slot| out.push(slot));
            }
        }
    }
}

/// The pass's slots of one host heap, with what names the ones to look at
/// again: a release by the entry of the view it ends, a change of host
/// copies by the memory it is told for.
struct Picks<T = crate::shadow::Shadow> {
    passes: u64,
    /// The counts of copy changes (`descriptor::stage::seq`) and of ended
    /// views (`descriptor::ended_count`) the last pass began at.
    seq: u64,
    ended: u64,
    /// Where the sweep's next share begins.
    #[cfg(feature = "diagnostics")]
    cursor: u32,
    slots: crate::host::FastMap<u32, Picked<T>>,
    /// (entry, slot) of the slots whose record names a table entry.
    by_entry: std::collections::BTreeSet<(u32, u32)>,
    /// The slots of each watched range.
    by_watch: crate::host::FastMap<(u64, u64), WatchSlots>,
    /// Active watches of up to 4 MiB, indexed by each 1 MiB bucket they meet.
    by_bucket: std::collections::BTreeMap<u64, crate::host::FastSet<(u64, u64)>>,
    /// Watches too large to index by bucket.
    large_watches: crate::host::FastSet<(u64, u64)>,
    /// Per host copy that slots' views read (by the copy's address): what
    /// they read of it ([`Span`]). Kept as slots are taken and put: a pass
    /// refreshes each copy over the span its views cover, and working the
    /// spans out from every slot at every pass was most of the pass (some
    /// 80,000 slots for 6,400 copies, each hashed into a map made anew).
    spans: crate::host::FastMap<usize, Span<T>>,
    /// The slots whose view reads a copy.
    views: u32,
    /// Cached snapshot of `(shadow, min_from, max_to)` for every entry in
    /// `spans`. Adding/removing a copy or moving an outer endpoint clears
    /// the cache immediately. A pass already using the old slice owns its own reference.
    published: Option<std::sync::Arc<[(std::sync::Arc<T>, u64, u64)]>>,
}

impl<T> Default for Picks<T> {
    fn default() -> Self {
        Self {
            passes: 0,
            seq: 0,
            ended: 0,
            #[cfg(feature = "diagnostics")]
            cursor: 0,
            slots: Default::default(),
            by_entry: Default::default(),
            by_watch: Default::default(),
            by_bucket: Default::default(),
            large_watches: Default::default(),
            spans: Default::default(),
            views: 0,
            published: None,
        }
    }
}

/// The views of [`Picks`]' slots that read one host copy: where they begin
/// and end in title memory, each with the number of views there. The span
/// they cover is from the lowest beginning to the highest end.
struct Span<T = crate::shadow::Shadow> {
    shadow: std::sync::Arc<T>,
    from: std::collections::BTreeMap<u64, u32>,
    to: std::collections::BTreeMap<u64, u32>,
    min_from: u64,
    max_to: u64,
}

/// Per host view heap: what each slot's buffer view reads, kept from pass to
/// pass ([`Picks`]). A heap's entry is dropped with the heap
/// ([`forget_heap`]). Without that, entries for destroyed heaps outlive them
/// for the run, and a recycled `HostHeap` address would reuse stale passes,
/// slots, spans and copies — the stale state is the worse half of the bug.
static HEAP_PICKS: std::sync::Mutex<Option<std::collections::HashMap<usize, Picks>>> =
    std::sync::Mutex::new(None);

/// Drops the per-heap buffer-view cache when a title descriptor heap's
/// `HostHeap` is destroyed (`crate::descriptor::Heap::drop`).
pub(crate) fn forget_heap(host: &crate::descriptor::host::HostHeap) {
    forget_heap_at(std::ptr::from_ref(host) as usize);
}

/// [`forget_heap`] by the address `heap_buffers` keys `Picks` by.
fn forget_heap_at(host_ptr: usize) {
    // Take the entry out under the lock and drop it after: a large view
    // heap's `Picks` holds tens of thousands of entries and `Arc<Shadow>`s.
    let gone = HEAP_PICKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|kept| kept.remove(&host_ptr));
    drop(gone);
}

const WATCH_BUCKET_SHIFT: u32 = 20;
const WATCH_LARGE: u64 = 4 << WATCH_BUCKET_SHIFT;

impl<T> Picks<T> {
    fn index_watch(&mut self, watch: (u64, u64)) {
        let (start, end) = watch;
        if end <= start {
            return;
        }
        if end - start > WATCH_LARGE {
            self.large_watches.insert(watch);
        } else {
            for bucket in (start >> WATCH_BUCKET_SHIFT)..=((end - 1) >> WATCH_BUCKET_SHIFT) {
                self.by_bucket.entry(bucket).or_default().insert(watch);
            }
        }
    }

    fn unindex_watch(&mut self, watch: (u64, u64)) {
        let (start, end) = watch;
        if end <= start {
            return;
        }
        if end - start > WATCH_LARGE {
            self.large_watches.remove(&watch);
        } else {
            for bucket in (start >> WATCH_BUCKET_SHIFT)..=((end - 1) >> WATCH_BUCKET_SHIFT) {
                if let std::collections::btree_map::Entry::Occupied(mut entry) = self.by_bucket.entry(bucket) {
                    entry.get_mut().remove(&watch);
                    if entry.get().is_empty() {
                        entry.remove();
                    }
                }
            }
        }
    }

    /// Appends the slots whose watches overlap the sorted, disjoint changes.
    fn slots_meeting(&self, changes: &[(u64, u64)], out: &mut Vec<u32>) {
        for &watch in &self.large_watches {
            if meets(changes, watch) {
                self.by_watch[&watch].append_to(out);
            }
        }
        if let &[(start, end)] = changes
            && start < end
            && start >> WATCH_BUCKET_SHIFT == (end - 1) >> WATCH_BUCKET_SHIFT
        {
            if let Some(watches) = self.by_bucket.get(&(start >> WATCH_BUCKET_SHIFT)) {
                for &watch in watches {
                    if watch.0 < end && watch.1 > start {
                        self.by_watch[&watch].append_to(out);
                    }
                }
            }
            return;
        }
        let mut previous_end: u64 = 0;
        for (i, &(start, end)) in changes.iter().enumerate() {
            if end <= start {
                continue;
            }
            // Each bucket sees all its changes on the first visit, even if the
            // last change in it continues into another bucket.
            let first = (start >> WATCH_BUCKET_SHIFT).max(previous_end.div_ceil(1 << WATCH_BUCKET_SHIFT));
            let last = (end - 1) >> WATCH_BUCKET_SHIFT;
            let prior = previous_end;
            previous_end = end;
            if first > last {
                continue;
            }
            for (&bucket, watches) in self.by_bucket.range(first..=last) {
                let rest = &changes[i + 1..];
                let count = if bucket == last {
                    rest.iter().take_while(|&&(at, _)| at >> WATCH_BUCKET_SHIFT == bucket).count()
                } else {
                    0
                };
                // A watch reaching this bucket has already matched if it began
                // before the preceding change ended, or before this bucket
                // when the current change crosses the boundary.
                let base = bucket << WATCH_BUCKET_SHIFT;
                let lower = if start < base { base } else { prior };
                let through = changes[i + count].1;
                for &watch in watches {
                    if watch.0 < through && watch.1 > start && watch.0 >= lower
                        && (watch.0 < end || meets(&rest[..count], watch))
                    {
                        self.by_watch[&watch].append_to(out);
                    }
                }
            }
        }
    }

    fn take(&mut self, slot: u32) -> Option<Picked<T>> {
        let was = self.slots.remove(&slot)?;
        if let Some(entry) = was.entry {
            self.by_entry.remove(&(entry, slot));
        }
        if let Some((shadow, from, to)) = &was.copy {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if let Some(span) = self.spans.get_mut(&key) {
                let mut from_removed = false;
                if let Some(n) = span.from.get_mut(from) {
                    *n -= 1;
                    if *n == 0 {
                        span.from.remove(from);
                        from_removed = true;
                    }
                }
                let mut to_removed = false;
                if let Some(n) = span.to.get_mut(to) {
                    *n -= 1;
                    if *n == 0 {
                        span.to.remove(to);
                        to_removed = true;
                    }
                }
                if span.from.is_empty() {
                    self.spans.remove(&key);
                    self.published = None;
                } else {
                    if from_removed && *from == span.min_from {
                        span.min_from = *span.from.keys().next().unwrap();
                        self.published = None;
                    }
                    if to_removed && *to == span.max_to {
                        span.max_to = *span.to.keys().next_back().unwrap();
                        self.published = None;
                    }
                }
                self.views -= 1;
            }
        }
        if let HashEntry::Occupied(mut watch) = self.by_watch.entry(was.watch)
            && watch.get_mut().remove(slot)
        {
            watch.remove();
            self.unindex_watch(was.watch);
        }
        Some(was)
    }

    fn put(&mut self, slot: u32, picked: Picked<T>) {
        if let Some(entry) = picked.entry {
            self.by_entry.insert((entry, slot));
        }
        if let Some((shadow, from, to)) = &picked.copy {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if let Some(span) = self.spans.get_mut(&key) {
                *span.from.entry(*from).or_default() += 1;
                *span.to.entry(*to).or_default() += 1;
                if *from < span.min_from {
                    span.min_from = *from;
                    self.published = None;
                }
                if *to > span.max_to {
                    span.max_to = *to;
                    self.published = None;
                }
            } else {
                let mut from_map = std::collections::BTreeMap::new();
                from_map.insert(*from, 1);
                let mut to_map = std::collections::BTreeMap::new();
                to_map.insert(*to, 1);
                self.spans.insert(
                    key,
                    Span { shadow: shadow.clone(), from: from_map, to: to_map, min_from: *from, max_to: *to },
                );
                self.published = None;
            }
            self.views += 1;
        }
        match self.by_watch.entry(picked.watch) {
            HashEntry::Occupied(mut watch) => watch.get_mut().insert(slot),
            HashEntry::Vacant(watch) => {
                watch.insert(WatchSlots::new(slot));
                self.index_watch(picked.watch);
            }
        }
        self.slots.insert(slot, picked);
    }

    /// A held descriptor still reads its old span. Skip the sweep check
    /// as well as the update until the drain publishes the slot's removal.
    fn refresh(
        &mut self,
        slot: u32,
        mirrored: Mirrored,
        inspect: impl FnOnce(&Self, Option<View>) -> Option<Picked<T>>,
    ) {
        if let Mirrored::Resolved(view) = mirrored {
            let now = inspect(self, view);
            self.update(slot, now);
        }
    }

    /// Updates `slot` to `now`, skipping all index/span mutations when nothing
    /// changed.
    fn update(&mut self, slot: u32, now: Option<Picked<T>>) {
        match (self.slots.get(&slot), now.as_ref()) {
            (None, None) => return,
            (Some(was), Some(next)) if was.same(next) => return,
            _ => {}
        }
        self.take(slot);
        if let Some(now) = now {
            self.put(slot, now);
        }
    }

    /// Returns the cached snapshot of `(shadow, min_from, max_to)` for every
    /// copy in `spans`, rebuilding only when a span was added, removed, or
    /// changed its outer endpoints.
    fn published_spans(&mut self) -> std::sync::Arc<[(std::sync::Arc<T>, u64, u64)]> {
        let snapshot = self.published.get_or_insert_with(|| {
            let built: Vec<_> =
                self.spans.values().map(|span| (span.shadow.clone(), span.min_from, span.max_to)).collect();
            std::sync::Arc::from(built)
        });
        snapshot.clone()
    }

    /// What a look at a slot no event named found changed, as an index of
    /// [`HEAP_SWEEP_FOUND`]: `before` and `now` what was kept of the slot
    /// and what is, `alive` whether its record names a view now.
    #[cfg(feature = "diagnostics")]
    fn unheard(before: Option<&Picked<T>>, alive: bool, now: Option<&Picked<T>>) -> Option<usize> {
        let had = before.and_then(|p| p.copy.as_ref());
        let has = now.and_then(|p| p.copy.as_ref());
        match (had, has) {
            (_, None) if before.is_some() && !alive => Some(0),
            (Some(_), None) => Some(1),
            (None, Some(_)) => Some(2),
            (Some(a), Some(b)) if !std::sync::Arc::ptr_eq(&a.0, &b.0) => Some(3),
            (Some(a), Some(b)) if (a.1, a.2) != (b.1, b.2) => Some(4),
            _ => None,
        }
    }
}

/// `ranges` in order, those that meet joined.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    // Reuse the change snapshot under the heap lock. Write each span
    // only when complete, always behind the next unread range.
    let Some(&(mut start, mut end)) = ranges.first() else {
        return ranges;
    };
    let mut kept = 0;
    for i in 1..ranges.len() {
        let (from, to) = ranges[i];
        if from <= end {
            end = end.max(to);
        } else {
            ranges[kept] = (start, end);
            kept += 1;
            (start, end) = (from, to);
        }
    }
    ranges[kept] = (start, end);
    ranges.truncate(kept + 1);
    ranges
}

/// Whether one of the ranges of [`joined`] meets `[start, end)`.
fn meets(joined: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    // The first that ends past `start`: they are apart, so in order by
    // their ends too.
    let k = joined.partition_point(|r| r.1 <= start);
    joined.get(k).is_some_and(|r| r.0 < end)
}
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if FRAME_LEN.load(Ordering::Acquire) != 0
        && let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut()
    {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
pub(crate) fn dispatched() -> u64 {
    DRAW_COUNTERS.iter().map(|s| s.dispatched.load(Ordering::Relaxed)).sum()
}

/// The host address of a root constant buffer view: its buffer's host
/// copy, or for a constant buffer not 256-byte aligned there (the console
/// needs 16) a copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end).
///
/// `size`: what the engine's setter stored for the view (0: nothing).
fn root_view(list: &HostList, memo: &mut Memo, address: u64, size: u64) -> Lookup<u64> {
    // A root view at a null address: a buffer of zeros, what a null view
    // reads, and no copy of the memory from 0 on.
    if crate::shadow::in_null_page(address) {
        return Ok(crate::shadow::zeros());
    }
    let Some(shadow) = memo.find_ref(address, 1, Asker::RootCbv)? else {
        return Ok(None);
    };
    let len = shadow.left(address).min(1 << 16);
    let gpu = shadow.gpu(address);
    // Who asks: with the engine's size, it is what the reader may read.
    let ask = if size != 0 { Ask::sized(Who::RootCbv, size) } else { Ask::sizeless(Who::RootCbv) };
    if gpu % 256 == 0 {
        shadow.refresh(list, address, len, ask);
        return Ok(Some(gpu));
    }
    // Memory the GPU owns: from its host copy, on the card where the list
    // stands.
    if shadow.owned() {
        shadow.refresh(list, address, len, ask);
        if let Some(gpu) = list.card_constants(shadow, address, len) {
            inc_card_constants(6);
            return Ok(Some(gpu));
        }
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, len as usize);
    }
    let Some((gpu, to)) = list.scratch(len) else {
        return Ok(None);
    };
    list.defer_fill(to, address as *const u8, len as usize, crate::host::StepFrom::FillRoot);
    Ok(Some(gpu))
}

/// The user-data dword `USER_VIEW_BIAS` of the root view at `slot` of
/// `roots`: the bytes it begins past 16 in the host copy `find` gives for
/// its address (`State::root_uav`, `State::root_srv`), or in a block
/// of `blocks` the list handed out (on 16 bytes in title memory and in the
/// list's upload memory alike).
/// shortcut: found again here, not taken from the list's slot.
fn view_bias(
    roots: &[Root],
    blocks: &[UploadBlock],
    slot: u8,
    bias_of: impl FnOnce(u64) -> Lookup<u32>,
) -> Result<u32, UploadUnavailable> {
    let Some(&Root::View(address, _)) = roots.get(usize::from(slot)) else {
        return Ok(0);
    };
    if blocks.iter().any(|b| b.start <= address && address - b.start < b.len) {
        return Ok((address & 15) as u32);
    }
    Ok(bias_of(address)?.unwrap_or(0))
}

/// Brings a root shader resource view at `address` in `shadow` up to date
/// for a draw: with a `size` from the engine's setter (`crate::rootsize`)
/// that many bytes, copied whole at submission with nothing asked of the
/// guards (`Shadow::refresh_exact`); without one `len` bytes from there,
/// as root views always were. Counted either way (diagnostics).
fn refresh_root_srv(list: &HostList, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: u64, size: u64, len: u64) {
    let left = shadow.left(address);
    if size != 0 {
        let len = size.min(left);
        #[cfg(feature = "diagnostics")]
        {
            crate::rootsize::used(false, address, size, len, left);
            crate::finals::view_bound(address as usize, len as usize);
        }
        shadow.refresh_exact(list, address, len, Ask::sized(Who::RootSrvSized, size));
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::rootsize::used(false, address, size, len, left);
    shadow.refresh(list, address, len, Ask::sizeless(Who::RootSrv));
}

/// Binds host address `gpu` as the root SRV at `param`, or with none the
/// buffer of zeros (`crate::shadow::zeros`): what a null view reads. False
/// if there is nothing to bind.
fn root_srv_at(sent: &mut Sent, list: &HostList, gpu: Option<u64>, param: u32, compute: bool) -> bool {
    let Some(gpu) = gpu.or_else(crate::shadow::zeros) else {
        return false;
    };
    // SAFETY: an open list; the address is in a buffer the list holds, or
    // in the buffer of zeros, which lives as long as the process.
    unsafe { sent.set(list, compute, param, Arg::Srv, gpu) };
    true
}

/// A kind of root argument a bind sends a host list ([`Sent`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Arg {
    Srv = 1,
    Cbv,
    Uav,
    Table,
    Constants,
}

const HAD_INLINE_WORDS: usize = 32;

/// One root parameter's argument as the host list has it.
struct Had {
    /// 0 while not known, else the [`Arg`].
    kind: u8,
    /// Number of valid words in `inline` (`u8::MAX` means `overflow` is active).
    inline_len: u8,
    /// A view's address or a table's handle.
    value: u64,
    /// Inline block of constants (covers all normal `<= 32` dword root constant
    /// parameters without a heap pointer chase).
    inline: [u32; HAD_INLINE_WORDS],
    /// Overflow storage for unusually large root constant blocks (`> 32` dwords).
    overflow: Vec<u32>,
}

impl Default for Had {
    fn default() -> Self {
        Self { kind: 0, inline_len: 0, value: 0, inline: [0; HAD_INLINE_WORDS], overflow: Vec::new() }
    }
}

impl Had {
    #[inline]
    fn words(&self) -> &[u32] {
        let n = usize::from(self.inline_len);
        if n <= HAD_INLINE_WORDS { &self.inline[..n] } else { &self.overflow }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u32] {
        let n = usize::from(self.inline_len);
        if n <= HAD_INLINE_WORDS { &mut self.inline[..n] } else { &mut self.overflow }
    }

    #[inline]
    fn set_words(&mut self, values: &[u32]) {
        if values.len() <= HAD_INLINE_WORDS {
            self.inline[..values.len()].copy_from_slice(values);
            self.inline_len = values.len() as u8;
        } else {
            self.inline_len = u8::MAX;
            self.overflow.clear();
            self.overflow.extend_from_slice(values);
        }
    }
}

/// The root arguments the host list has, by bind point (graphics, compute)
/// and root parameter, as the binds sent them under the root signature set
/// there ([`State::host_roots`]): a bind sends an argument only if it is
/// another than the list has. A list keeps its root arguments from draw to
/// draw while the root signature stays, and vkd3d-proton does not compare
/// them: every set marks its parameter dirty, and the next draw sends the
/// driver what is dirty (the constants, the tables' offsets, the root
/// descriptors), equal or not.
///
/// Known from the root signature's set on ([`Sent::begin`]). Whatever else
/// sets root arguments on the list, a pass of the layer's, sets its own
/// root signature for them, after which the next bind sets the pipeline's
/// again (`State::host_compute_lost`, `State::set_again`). A dword written
/// alone into a block of constants leaves the block not known
/// ([`Sent::forget`]).
#[derive(Default)]
struct Sent {
    had: [Vec<Had>; 2],
    cbv_epoch: [u64; 2],
}

impl Sent {
    /// A root signature was set at the bind point: none of its arguments is
    /// known.
    fn begin(&mut self, compute: bool) {
        self.had[usize::from(compute)].iter_mut().for_each(|h| h.kind = 0);
    }

    /// Root CBVs are declared `DATA_STATIC_WHILE_SET_AT_EXECUTE`, so an
    /// intervening GPU write/barrier (`indirect_epoch` advance) must re-emit
    /// root CBV binds even when the GPU VA is unchanged.
    fn sync_cbv_epoch(&mut self, compute: bool, epoch: u64) {
        let side = usize::from(compute);
        if self.cbv_epoch[side] != epoch {
            self.cbv_epoch[side] = epoch;
            for h in &mut self.had[side] {
                if h.kind == Arg::Cbv as u8 {
                    h.kind = 0;
                }
            }
        }
    }

    fn forget(&mut self, compute: bool, param: u32) {
        if let Some(h) = self.had[usize::from(compute)].get_mut(param as usize) {
            h.kind = 0;
        }
    }

    #[inline]
    fn at(&mut self, compute: bool, param: u32) -> &mut Had {
        let had = &mut self.had[usize::from(compute)];
        if had.len() <= param as usize {
            had.resize_with(param as usize + 1, Had::default);
        }
        &mut had[param as usize]
    }

    /// Sets the view at address `value`, or the table at handle `value`, at
    /// root parameter `param`, unless the list has it there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; the address is
    /// in memory that lives until the list has run, the handle in the bound
    /// heap.
    #[inline]
    unsafe fn set(&mut self, list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) {
        use crate::tablefill::{N, add};
        let table = kind == Arg::Table;
        let had = self.at(compute, param);
        if (had.kind, had.value) == (kind as u8, value) {
            add(if table { N::RootTablesSame } else { N::RootViewsSame }, 1);
            return;
        }
        (had.kind, had.value) = (kind as u8, value);
        add(if table { N::RootTables } else { N::RootViews }, 1);
        let l = &list.list;
        // SAFETY: the caller's.
        unsafe {
            match (kind, compute) {
                (Arg::Srv, false) => l.SetGraphicsRootShaderResourceView(param, value),
                (Arg::Srv, true) => l.SetComputeRootShaderResourceView(param, value),
                (Arg::Cbv, false) => l.SetGraphicsRootConstantBufferView(param, value),
                (Arg::Cbv, true) => l.SetComputeRootConstantBufferView(param, value),
                (Arg::Uav, false) => l.SetGraphicsRootUnorderedAccessView(param, value),
                (Arg::Uav, true) => l.SetComputeRootUnorderedAccessView(param, value),
                (Arg::Table, false) => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Table, true) => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Constants, _) => unreachable!("constants are set whole (Sent::constants)"),
            }
        }
    }

    /// Sets the constants `values`, the whole of root parameter `param`,
    /// unless the list has them there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; `values` covers
    /// the parameter.
    #[inline]
    unsafe fn constants(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        use crate::tablefill::{N, add};
        let had = self.at(compute, param);
        if had.kind == Arg::Constants as u8 {
            let prev = had.words();
            if prev.len() == values.len() {
                let mut lo = 0usize;
                while lo < values.len() && prev[lo] == values[lo] {
                    lo += 1;
                }
                if lo == values.len() {
                    add(N::RootConstantsSame, 1);
                    return;
                }
                let mut hi = values.len() - 1;
                while hi > lo && prev[hi] == values[hi] {
                    hi -= 1;
                }
                let span = (hi - lo + 1) as u32;
                had.words_mut()[lo..=hi].copy_from_slice(&values[lo..=hi]);
                add(N::RootConstants, 1);
                let l = &list.list;
                // SAFETY: the caller's; `lo..=hi` lies within `values`.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, span, values.as_ptr().add(lo).cast(), lo as u32);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, span, values.as_ptr().add(lo).cast(), lo as u32);
                    }
                }
                return;
            }
        }
        had.kind = Arg::Constants as u8;
        had.set_words(values);
        add(N::RootConstants, 1);
        let (l, count) = (&list.list, values.len() as u32);
        // SAFETY: the caller's.
        unsafe {
            if compute {
                l.SetComputeRoot32BitConstants(param, count, values.as_ptr().cast(), 0);
            } else {
                l.SetGraphicsRoot32BitConstants(param, count, values.as_ptr().cast(), 0);
            }
        }
    }
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Resolve before taking a dynamic slot. A refused upload leaves the
/// entry vacant, while an ordinary missing or read-only copy gets a null.
#[inline]
fn root_uav_slot(
    slots: &mut crate::host::FastMap<(usize, u64, u64), RootSlot>,
    heap: usize,
    address: Option<u64>,
    find: impl FnOnce(u64) -> Lookup<std::sync::Arc<crate::shadow::Shadow>>,
    make: impl FnOnce(Option<(u64, &crate::shadow::Shadow)>) -> Option<u32>,
) -> Option<&RootSlot> {
    let vacant = match slots.entry((heap, address.unwrap_or(0), 0)) {
        HashEntry::Occupied(slot) => return Some(slot.into_mut()),
        HashEntry::Vacant(slot) => slot,
    };
    let copy = match address {
        Some(a) => find(a).ok()?,
        None => None,
    };
    #[cfg(feature = "diagnostics")]
    let had_copy = copy.is_some();
    let shadow = copy.filter(|s| {
        let flags = s.host_shape().1;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            once!("root UAV: of a buffer whose host copy shaders cannot write");
            return false;
        }
        true
    });
    let index = make(address.zip(shadow.as_deref()))?;
    #[cfg(feature = "diagnostics")]
    if address.is_some() && shadow.is_none() {
        use crate::descriptor::host::buffer_null as w;
        crate::nullviews::path(crate::nullviews::PATH_ROOT);
        crate::nullviews::made_null(if had_copy { w::NOT_WRITABLE } else { w::NO_COPY });
    }
    Some(vacant.insert((index, shadow)))
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

// A missing record compacts target_views. A later, shorter binding can
// match all surviving views but must still publish the complete set to RR.
fn same_target_views<T: PartialEq>(
    previous_handles: usize,
    views: &[T],
    handles: &[u64],
    mut resolve: impl FnMut(u64) -> Option<T>,
) -> bool {
    previous_handles == views.len()
        && handles.len() == views.len()
        && handles.iter().zip(views).all(|(&handle, view)| resolve(handle).as_ref() == Some(view))
}

/// A driver fast-fail never returns to the timed bind log. Leave one
/// self-contained record on the recording thread's stack while tracing a
/// graphics PSO switch. A small dump may have the stack but no PSO heap.
/// Keep the layout stable for a debugger without matching symbols.
#[repr(C)]
struct GraphicsBindMarker {
    tag: [u8; 8],
    blob: [u8; 32],
    list_id: u64,
    list: u64,
    pso: u64,
    root: u64,
    mesh: u8,
    prewarmed: u8,
    compute_list: u8,
    compute_pso: u8,
    has_pso_unk: u8,
    has_root_unk: u8,
    reserved: [u8; 2],
}

// Keep the stack frame out of the untraced path and the marker setup
// outside the measured interval. No locks, file writes or extra COM calls.
#[inline(never)]
fn trace_graphics_bind(
    list: &HostList,
    list_id: u64,
    p: &HostPipeline,
    trace: &crate::pipeline::host::BindTrace,
    set_pipeline: impl FnOnce(),
) -> (&'static str, u64) {
    let mut marker = GraphicsBindMarker {
        tag: *b"VPSOBND1",
        blob: trace.blob.as_bytes().try_into().unwrap_or([b'?'; 32]),
        list_id,
        list: list.list.as_raw() as u64,
        pso: p.pso.as_raw() as u64,
        root: p.root.as_raw() as u64,
        mesh: u8::from(p.mesh),
        prewarmed: u8::from(trace.prewarmed),
        compute_list: u8::from(list.compute),
        compute_pso: u8::from(p.compute),
        has_pso_unk: u8::from(p.pso_unk.is_some()),
        has_root_unk: u8::from(p.root_unk.is_some()),
        reserved: [0; 2],
    };
    // Best effort in optimized builds. Invalidate the tag on normal return
    // so a later stack scan can distinguish a completed bind.
    let active = std::hint::black_box(&mut marker);
    let measured = trace.measure(set_pipeline);
    let active = std::hint::black_box(active);
    active.tag = [0; 8];
    std::hint::black_box(active);
    measured
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        self.clear();
        self.pipeline = pipeline as usize;
    }

    /// What dropping it and taking `State::default()` did, keeping the
    /// containers' capacity (`crate::host::Reuse`): the dynamic slots given
    /// back first, as [`Drop`] does, then each field in the order of its
    /// declaration, the order they were dropped in (what the slots showed,
    /// `held`, the state's place in the order of lists and the root slots'
    /// copies, goes after the slots).
    pub(crate) fn clear(&mut self) {
        use crate::host::Reuse;
        let State {
            pipeline,
            heaps,
            graphics,
            compute,
            vertex,
            index,
            targets,
            depth,
            targets_key,
            depth_state,
            targets_noted,
            topology,
            topology_set,
            host_topology,
            pending_replay,
            dirty_targets,
            target_handles,
            depth_handle,
            targets_set,
            target_views,
            depth_view,
            viewports,
            scissors,
            blend,
            stencil,
            depth_bounds,
            quad_mask,
            quad_classed,
            quad_bits,
            #[cfg(feature = "diagnostics")]
            quad_unused,
            #[cfg(feature = "diagnostics")]
            views,
            host_pipeline,
            host_roots,
            sent: _,
            host_heaps,
            heap_tables,
            dynamic,
            held,
            live,
            seen,
            root_uav_slots,
            table_slots,
            persistent_fast,
            persistent,
            built_pool,
            lent,
            singles,
            list_views,
            byte_views,
            own_cache_list,
            own_table_cache,
            last_list_view,
            place_slab,
            last_staged_heap,
            last_sig,
            tables_gone,
            upload_blocks,
            part,
            scratch,
            memo,
            input_vertex,
            input_index,
            input_copies,
            rect_indirect_cache,
            fed_held,
            kept_list,
            kept_ptrs,
            noted_pipelines,
            kept_unk,
            cbv_cache_key,
            cbv_gpu_cache,
            const_raw_srv,
            srv_cache_key,
            srv_gpu_cache,
            fed_srv_pad_cache,
            srv_pad_gpu_key,
            srv_pad_gpu_cache,
            fed_pad_gpu_cache,
            fed_table_srv_cache,
            table_srv_cache_key,
            table_srv_slot_cache,
            placeholder_slots,
            placeholder_epoch,
            null_shape_slots,
            bundle_cache,
            bundle_slots,
            bundle_scratch,
            promoted_stage_cache,
            promoted_records,
        } = self;
        for &(heap, first, n) in dynamic.iter() {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        *pipeline = 0;
        *heaps = [0; 2];
        graphics.reuse();
        compute.reuse();
        *vertex = [VertexView::default(); 32];
        *index = IndexView::default();
        targets.reuse();
        *depth = 0;
        *targets_key = 0;
        *depth_state = 0;
        *targets_noted = None;
        *topology = 0;
        *topology_set = false;
        *host_topology = None;
        *pending_replay = true;
        *dirty_targets = false;
        target_handles.reuse();
        *depth_handle = 0;
        *targets_set = false;
        target_views.reuse();
        *depth_view = None;
        viewports.reuse();
        scissors.reuse();
        *blend = None;
        *stencil = None;
        *depth_bounds = None;
        *quad_mask = None;
        *quad_classed = None;
        *quad_bits = 0;
        #[cfg(feature = "diagnostics")]
        {
            *quad_unused = false;
        }
        #[cfg(feature = "diagnostics")]
        views.reuse();
        *host_pipeline = 0;
        *host_roots = [0; 2];
        *host_heaps = [0; 2];
        *heap_tables = [(0, 0); 2];
        dynamic.reuse();
        held.reuse();
        live.end();
        seen.clear();
        root_uav_slots.reuse();
        table_slots.iter_mut().flatten().for_each(SlotTable::forget);
        for slot in persistent_fast.iter_mut() {
            if let Some(built) = slot.take() {
                built_pool.recycle(built);
            }
        }
        for (_, built) in persistent.drain() {
            built_pool.recycle(built);
        }
        persistent.reuse();
        if let Some(built) = lent.as_mut() {
            built.reuse();
        }
        *singles = SingleSlots::default();
        list_views.reuse();
        byte_views.reuse();
        *own_cache_list = 0;
        own_table_cache.reuse();
        *last_list_view = (0, 0, 0);
        place_slab.clear();
        *last_staged_heap = (0, false);
        *last_sig = (0, 0, None);
        *tables_gone = false;
        upload_blocks.reuse();
        *part = 0;
        scratch.clear();
        memo.clear();
        *input_vertex = None;
        *input_index = None;
        input_copies.clear();
        *rect_indirect_cache = None;
        *fed_held = (0, 0);
        *kept_list = 0;
        kept_ptrs.clear();
        noted_pipelines.clear();
        kept_unk.reuse();
        *cbv_cache_key = Default::default();
        cbv_gpu_cache.clear();
        const_raw_srv.clear();
        *srv_cache_key = (0, 0, 0, 0);
        srv_gpu_cache.clear();
        fed_srv_pad_cache.clear();
        *srv_pad_gpu_key = (0, 0, 0, 0, 0);
        srv_pad_gpu_cache.clear();
        fed_pad_gpu_cache.clear();
        fed_table_srv_cache.clear();
        *table_srv_cache_key = Default::default();
        table_srv_slot_cache.clear();
        placeholder_slots.clear();
        *placeholder_epoch = 0;
        null_shape_slots.clear();
        bundle_cache.clear();
        *bundle_slots = SingleSlots::default();
        bundle_scratch.clear();
        promoted_stage_cache.invalidate();
        promoted_records.clear();
    }

    /// Flushes buffered COM holds into `list`'s deferred holds under one lock
    /// before `list` is checked for `untouched()` or closed.
    pub(crate) fn flush_kept(&mut self, list: &HostList) {
        if self.kept_list == list.id() && !self.kept_unk.is_empty() {
            list.keep_batch(&mut self.kept_unk);
        }
    }

    #[inline]
    fn keep_unk(&mut self, list: &HostList, id: usize, unk: Option<&windows::core::IUnknown>) {
        if self.kept_ptrs.insert(id)
            && let Some(unk) = unk
        {
            if self.kept_list == list.id() {
                self.kept_unk.push(KeptUnk(id, unk.clone()));
            } else {
                list.keep(unk);
            }
        }
    }

    /// The list handed `[at, at + len)` out to the title (`list.rs`,
    /// `allocate_upload`).
    pub(crate) fn upload_block(&mut self, at: u64, len: u64) {
        if len > 0 {
            self.upload_blocks.push(UploadBlock { start: at, len, copy: None });
        }
    }

    /// Whether `address` lies in a block the list handed out.
    fn in_upload_block(&self, address: u64) -> bool {
        self.upload_blocks.iter().any(|b| b.start <= address && address - b.start < b.len)
    }

    /// For a root view at `address` inside a block the list handed out:
    /// the address's offset and GPU address in the host list's upload
    /// memory. The list fills the bytes at submission, once per block.
    fn upload_view(&mut self, list: &HostList, address: u64) -> Option<(u64, u64)> {
        let block = self.upload_blocks.iter_mut().find(|b| b.start <= address && address - b.start < b.len)?;
        if block.copy.is_none() {
            let (buffer, offset, gpu, to) = list.scratch_view(block.len)?;
            list.defer_fill(to, block.start as *const u8, block.len as usize, crate::host::StepFrom::FillUpload);
            block.copy = Some((buffer.to_owned(), offset, gpu));
        }
        let (_, offset, gpu) = block.copy.as_ref()?;
        let into = address - block.start;
        #[cfg(feature = "diagnostics")]
        {
            UPLOAD_VIEWS[0].fetch_add(1, Ordering::Relaxed);
            UPLOAD_VIEWS[1].fetch_add(block.len - into, Ordering::Relaxed);
        }
        Some((offset + into, gpu + into))
    }

    /// Same as [`Self::upload_view`], also returning how many bytes remain in
    /// the upload block starting at `address`.
    fn upload_view_left(&mut self, list: &HostList, address: u64) -> Option<(u64, u64, u64)> {
        let block = self.upload_blocks.iter_mut().find(|b| b.start <= address && address - b.start < b.len)?;
        if block.copy.is_none() {
            let (buffer, offset, gpu, to) = list.scratch_view(block.len)?;
            list.defer_fill(to, block.start as *const u8, block.len as usize, crate::host::StepFrom::FillUpload);
            block.copy = Some((buffer.to_owned(), offset, gpu));
        }
        let (_, offset, gpu) = block.copy.as_ref()?;
        let into = address - block.start;
        let left = block.len - into;
        #[cfg(feature = "diagnostics")]
        {
            UPLOAD_VIEWS[0].fetch_add(1, Ordering::Relaxed);
            UPLOAD_VIEWS[1].fetch_add(left, Ordering::Relaxed);
        }
        Some((offset + into, gpu + into, left))
    }

    /// Same as [`Self::upload_view_left`], returning `(buffer, offset, left)` so
    /// a raw SRV descriptor can be created directly over the upload block.
    fn upload_view_resource(&mut self, list: &HostList, address: u64) -> Option<(ID3D12Resource, u64, u64)> {
        let block = self.upload_blocks.iter_mut().find(|b| b.start <= address && address - b.start < b.len)?;
        if block.copy.is_none() {
            let (buffer, offset, gpu, to) = list.scratch_view(block.len)?;
            list.defer_fill(to, block.start as *const u8, block.len as usize, crate::host::StepFrom::FillUpload);
            block.copy = Some((buffer.to_owned(), offset, gpu));
        }
        let (buffer, offset, _) = block.copy.as_ref()?;
        let into = address - block.start;
        let left = block.len - into;
        Some((buffer.clone(), offset + into, left))
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        if self.pending_replay {
            self.host_topology = None;
            return;
        }
        self.apply_topology(list);
    }

    fn apply_topology(&mut self, list: &HostList) {
        let host = match self.topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(self.topology, "topology: a console topology is drawn as a triangle list");
                4
            }
            t => t,
        };
        if self.host_topology == Some(host) {
            return;
        }
        self.host_topology = Some(host);
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        // A pipeline set puts its own sample mask back on the four pixels of
        // the quad.
        #[cfg(feature = "diagnostics")]
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::ResetUnused, 1);
        }
        self.quad_mask = None;
        self.quad_classed = None;
    }

    /// The title's quad sample mask (slot 142, vt+0x470): sixteen bits of
    /// sample enables for each pixel of a 2 x 2 quad, from the low bits up the
    /// pixels at (x even, y even), (x odd, y even), (x even, y odd) and (x odd,
    /// y odd) of the window. In place of the pipeline's sample mask until the
    /// next pipeline set. (The order of the four is inferred from the
    /// hardware's layout of these masks, not read in code.)
    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        self.quad_mask = Some(mask);
        self.quad_classed = None;
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Set, 1);
            if mask != u64::MAX {
                quad_count(QuadN::SetOther, 1);
                self.quad_unused = true;
            }
            quad_value_seen(mask);
        }
    }

    /// What the quad sample mask does to a draw with `p`.
    fn quad_class(&mut self, p: &HostPipeline) -> Quad {
        let Some(mask) = self.quad_mask else {
            return Quad::Whole;
        };
        // The mask and the pipeline's samples and sample mask say it all: kept
        // until the title sets either.
        let key = std::ptr::from_ref(p) as usize;
        if let Some((k, class)) = self.quad_classed
            && k == key
        {
            return class;
        }
        let class = Self::quad_class_of(mask, p);
        self.quad_classed = Some((key, class));
        class
    }

    fn quad_class_of(mask: u64, p: &HostPipeline) -> Quad {
        // Only the target's samples count: bit 0 alone for one sample.
        let all = if p.samples >= 16 { 0xffff } else { (1u32 << p.samples) - 1 };
        let fields = [0, 1, 2, 3].map(|i| (mask >> (16 * i)) as u32 & all);
        if fields.iter().all(|&f| f == p.sample_mask & all) {
            return Quad::Whole;
        }
        let pixels = fields.iter().enumerate().fold(0, |b, (i, &f)| b | u32::from(f != 0) << i);
        Quad::Pixels(pixels, fields.iter().any(|&f| f != 0 && f != all))
    }

    /// A draw with the bound pipeline whose quad sample mask enables no pixel
    /// and whose first stage stores nothing: it is not recorded (no pixel of
    /// it exists, and its vertices leave nothing behind).
    fn masked_out(&mut self) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return false;
        };
        self.masked_out_with(p)
    }

    fn masked_out_with(&mut self, p: &HostPipeline) -> bool {
        let out = skip_masked_draw(self.quad_class(p), || {
            p.stages.first().is_some_and(|s| s.translated().stores || s.translated().stores_images)
        });
        #[cfg(feature = "diagnostics")]
        if out {
            quad_count(QuadN::Skipped, 1);
            self.quad_used();
        }
        out
    }

    /// The host pipeline a draw with `p`, the bound pipeline's, runs with:
    /// its quad mask variant (`crate::pipeline::quad_pipeline`) when the quad
    /// sample mask leaves out pixels of the quad, with their bits for its
    /// pixel stage; `p` itself otherwise, and while the variant is being made
    /// or when it cannot be (drawn whole, as without the mask).
    fn quad_pipeline<'p>(&mut self, p: &'p HostPipeline) -> &'p HostPipeline {
        #[cfg(feature = "diagnostics")]
        if self.quad_mask.is_some() {
            self.quad_used();
        }
        let Quad::Pixels(pixels, _partial) = self.quad_class(p) else {
            return p;
        };
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Pixels0 as usize + pixels.count_ones() as usize, 1);
            if _partial {
                quad_count(QuadN::Partial, 1);
            }
        }
        match crate::pipeline::quad_pipeline(self.pipeline as This) {
            // (the same geometry stage, or none, as the draw was checked for)
            Some(v) if v.rects == p.rects && v.mesh == p.mesh => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Variant, 1);
                self.quad_bits = pixels;
                v
            }
            _ => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Whole, 1);
                p
            }
        }
    }

    /// Diagnostics: a draw used the quad sample mask set last.
    #[cfg(feature = "diagnostics")]
    fn quad_used(&mut self) {
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::UsedSets, 1);
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    /// The title binds the view table at `handle` at root parameter `slot`:
    /// the slot takes what describes it (`crate::tablefill`). A table the
    /// thread has just filled is a new table with that fill's layout,
    /// whatever the slot had. With no fill before it, the address the slot
    /// had last is the table it had (the title binds a table again with no
    /// fill only within the list it filled it in) and nothing changes;
    /// another address is a persistent table's or nothing described it,
    /// and a slot nothing described asks again at its next bind (the
    /// persistent tables are read once the title has made them).
    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        self.set_table_noted(compute, slot, handle, crate::tablefill::noted(handle));
    }

    /// [`Self::set_table`] with the fill noted taken already
    /// (`crate::tablefill::noted`, on the thread that filled it: a list
    /// written down is translated on another, `crate::list::thin`).
    pub(crate) fn set_table_noted(&mut self, compute: bool, slot: u32, handle: u64, noted: Option<u64>) {
        let slots = &mut self.table_slots[usize::from(compute)];
        let s = slot as usize;
        if slots.len() <= s {
            slots.resize_with(s + 1, SlotTable::default);
        }
        let at = &mut slots[s];
        at.used = true;
        if let Some(layout) = noted {
            // Preserve an existing standing/prior transient list across
            // redundant set_table calls without an intervening draw or after
            // an intervening persistent/unfilled bind at the same root slot.
            at.built.prior |= at.built.made;
            // A ring refill can overwrite a table still bound through any
            // other slot, including the other graphics/compute root set.
            self.promoted_stage_cache.bump_generation();
            (at.table, at.described, at.built.made) = (handle, Described::Transient(layout), false);
        } else if at.table != handle || at.described == Described::None {
            at.built.prior |= at.built.made;
            (at.table, at.described, at.built.made) = (handle, crate::tablefill::unfilled(handle), false);
        }
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        set(self.roots(compute), slot, Root::View(address, size));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i)
                && *slot != *v
            {
                *slot = *v;
                changed = true;
            }
        }
        if changed {
            self.input_vertex = None;
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let mut changed = false;
        let zero = VertexView::default();
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            if *slot != zero {
                *slot = zero;
                changed = true;
            }
        }
        if changed {
            self.input_vertex = None;
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().unwrap_or_default();
        if self.index != next {
            self.index = next;
            self.input_index = None;
        }
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        let next_depth = crate::descriptor::dsv_record(depth);
        let same = self.targets_set
            && next_depth == self.depth_view
            && self.targets.len() == self.target_views.len()
            && (self.depth_view.is_none() || self.depth != 0)
            && same_target_views(self.target_handles.len(), &self.target_views, handles, crate::descriptor::rtv_record);
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        if same {
            return;
        }
        self.target_views.clear();
        for &h in handles {
            match crate::descriptor::rtv_record(h) {
                Some(record) => self.target_views.push(record),
                None => once!(
                    handle = format_args!("{h:#x}"),
                    "render target: no recorded view"
                ),
            }
        }
        self.depth_view = next_depth;
        if self.depth_view.is_some_and(|record| crate::resource::depth_and_unordered(record.resource)) {
            crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
        }
        if self.pending_replay {
            self.targets_noted = None;
            return;
        }
        self.targets_viewed(list);
    }

    /// The targets the title set last, set on `list`: host views of the
    /// views its handles named then.
    fn targets_viewed(&mut self, list: &HostList) {
        let Some(host) = crate::host::host() else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        self.targets_noted = None;
        self.targets.clear();
        let mut rtvs = std::mem::take(&mut self.scratch.rtvs);
        rtvs.clear();
        let collect_rr = crate::rr::gbuffer::active(self.target_handles.len(), self.depth_view.is_some());
        let mut gb_slots = smallvec::SmallVec::<[(usize, u32); 8]>::new();
        for record in &self.target_views {
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                if collect_rr {
                    gb_slots.push((0, 0));
                }
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    rtvs.push(host.rtv(rtvs.len() as u32, None, Some(&desc)));
                }
                continue;
            };
            let desc = record.desc();
            if collect_rr {
                let fmt = desc.as_ref().map_or(0, |d| d.Format.0 as u32);
                gb_slots.push((record.resource as usize, fmt));
            }
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            rtvs.push(host.rtv(rtvs.len() as u32, Some(texture), desc.as_ref()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let mut gb_depth_fmt = 0u32;
        let dsv = self.depth_view.and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            let dd = record.depth_desc();
            gb_depth_fmt = dd.as_ref().map_or(0, |d| d.Format.0 as u32);
            self.depth_state = depth_state(texture, dd.as_ref());
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some(host.dsv(texture, dd.as_ref()))
        });
        if collect_rr {
            // Missing records and unrepresentable null views shift the host slots.
            // Still show the binding to a probe, but never use it as a mapped pass.
            let complete = rtvs.len() == self.target_handles.len();
            crate::rr::gbuffer::bound(&gb_slots, self.depth, gb_depth_fmt, complete);
        }
        self.targets_key = self.targets.iter().fold(self.depth as u64, |key, &t| key.rotate_left(17) ^ t as u64) << 2 | 2;
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
        self.scratch.rtvs = rtvs;
    }

    /// The bound targets for a zone's name (`crate::cardzones`): the size
    /// of the first one's texture (the depth texture's with none), and how
    /// many there are.
    fn targets_name(&self) -> std::borrow::Cow<'static, str> {
        let first = self.targets.first().copied().or((self.depth != 0).then_some(self.depth));
        let Some(texture) = first.and_then(|t| crate::resource::host_resource(t as crate::object::This)) else {
            return "draws, no target".into();
        };
        // SAFETY: a live host texture.
        let desc = unsafe { texture.GetDesc() };
        let depth = if self.depth != 0 { " and depth" } else { "" };
        match self.targets.len() {
            0 => format!("draws {}x{}, depth only", desc.Width, desc.Height).into(),
            1 => format!("draws {}x{}, 1 target{depth}", desc.Width, desc.Height).into(),
            n => format!("draws {}x{}, {n} targets{depth}", desc.Width, desc.Height).into(),
        }
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list lazily when `pending_replay` is set, or skipped when
    /// bit-identical to the currently bound values.
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        if !self.pending_replay && viewports_eq(&self.viewports, viewports) {
            return;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        if !self.pending_replay {
            crate::draw::viewports(list, viewports);
        }
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if !self.pending_replay && rects_eq(&self.scissors, rects) {
            return;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if !self.pending_replay {
            crate::draw::scissors(list, rects);
        }
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        let next = factor.copied().unwrap_or([1.0; 4]);
        if !self.pending_replay && self.blend.is_some_and(|cur| f32_array_eq(&cur, &next)) {
            return;
        }
        self.blend = Some(next);
        if !self.pending_replay {
            crate::draw::blend_factor(list, Some(&next));
        }
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if !self.pending_replay && self.stencil == Some(reference) {
            return;
        }
        self.stencil = Some(reference);
        if !self.pending_replay {
            crate::draw::stencil_ref(list, reference);
        }
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        let next = [min, max];
        if !self.pending_replay && self.depth_bounds.is_some_and(|cur| f32_array_eq(&cur, &next)) {
            return;
        }
        self.depth_bounds = Some(next);
        if !self.pending_replay {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// Work of the layer's recorded on the host list set its own compute root signature and
    /// pipeline (`crate::rt`): the next dispatch sets the title's again.
    pub(crate) fn host_compute_lost(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is marked to be
    /// replayed lazily before the next graphics draw ([`Self::flush_replay`]).
    /// Empty trailing lists and compute-only segments pay zero graphics state
    /// setup cost.
    pub(crate) fn replay(&mut self, list: &HostList) {
        crate::cardzones::own(list, crate::cardzones::START);
        self.part += 1;
        self.place_slab.clear();
        self.promoted_stage_cache.invalidate();
        for block in &mut self.upload_blocks {
            block.copy = None;
        }
        self.mark_replay_needed(false);
    }

    /// Something not of ours recorded into `list` and left it in a state of
    /// its own (NGX, `crate::dlss`): as for a new list ([`Self::replay`]),
    /// the next draw or dispatch sets the heaps, root signatures and
    /// pipeline, and graphics fixed-function state is replayed before the next
    /// graphics draw.
    pub(crate) fn after_foreign(&mut self, _list: &HostList) {
        self.mark_replay_needed(true);
    }

    /// Marks host pipeline/roots/heaps/inputs invalid and defers graphics
    /// fixed-function replay until [`Self::flush_replay`] before a graphics draw.
    fn mark_replay_needed(&mut self, dirty_targets: bool) {
        self.rect_indirect_cache = None;
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.input_vertex = None;
        self.input_index = None;
        self.host_topology = None;
        self.pending_replay = true;
        self.dirty_targets |= dirty_targets;
    }

    /// Replays deferred graphics fixed-function state onto `list` just before
    /// a graphics draw or mesh dispatch.
    fn flush_replay(&mut self, list: &HostList) {
        if !self.pending_replay {
            return;
        }
        self.pending_replay = false;
        if self.topology_set {
            self.apply_topology(list);
        }
        if self.targets_set {
            self.targets_viewed(list);
        } else if self.dirty_targets {
            // The title set none: clear any foreign/plane-pass depth target.
            // SAFETY: an open list.
            unsafe { list.list.OMSetRenderTargets(0, None, false, None) };
        }
        self.dirty_targets = false;
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table: outside the bound heaps, read as 0"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "root argument: a shader reads one the title did not set, it reads 0"
                );
                0
            }
        }
    }

    /// The title address of the ray-tracing structure the view at dword `dword` of the
    /// descriptor table of root parameter `slot` names (`crate::bvh::structure_view`).
    fn structure_view_address(&self, compute: bool, slot: u8, dword: u32) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4).as_ref().and_then(crate::bvh::structure_view)
    }

    /// A user-data dword the host computes for a translated shader
    /// (`larp_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use larp_shader::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
            USER_ZERO,
        };
        // Set between the parts of a large dispatch (`group_base`).
        if kind == USER_GROUP_BASE {
            return 0;
        }
        // Added to the row of every other user-data read (`USER_ZERO`).
        if kind == USER_ZERO {
            return 0;
        }
        // The pixels of the quad the draw enables ([`State::quad_pipeline`]).
        if kind == USER_QUAD_MASK {
            return self.quad_bits;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // ([`view_bias`]; a bind takes it with the list's memo,
            // `State::bind`.)
            return view_bias(self.roots_ref(compute), &self.upload_blocks, slot, |a| {
                Ok(crate::shadow::try_find(a, 1)?.map(|s| (s.offset(a) & 15) as u32))
            }).unwrap_or(0);
        }
        if kind.wrapping_sub(larp_shader::emit::sites::USER_RTAS) < u32::from(larp_shader::emit::sites::RTAS_VIEWS) {
            // The host structure view a ray query traces (`bind` binds it); the shader
            // does not read the dword.
            return 0;
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "host value: a shader reads one this build does not know, it reads 0");
            return 0;
        }
        // The title address of the buffer view at that dword of the table,
        // or of the ray-tracing structure a view names (the passes that walk
        // structures read the view's address dwords as numbers).
        let view = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        let address = view
            .as_ref()
            .and_then(|view| {
                crate::descriptor::host::buffer_range(view)
                    .map(|range| range.0)
                    .or_else(|| crate::bvh::structure_view(view))
            })
            .unwrap_or(0);
        if address == 0 {
            once!(slot, dword, view = ?view, "buffer view address: a shader takes it of a view that is not there, it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(
        &mut self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let mut addresses = std::mem::take(&mut self.scratch.addresses);
        let mut constants = std::mem::take(&mut self.scratch.constants);
        addresses.clear();
        constants.clear();
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address, _) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        let ready = crate::memory::ready(list, heap, &addresses, &constants, writes);
        self.scratch.addresses = addresses;
        self.scratch.constants = constants;
        ready
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Requests the bound pipeline once, before deciding which inputs a
    /// direct draw or mesh dispatch needs. Its lifetime is the title pipeline's.
    fn direct_pipeline<'p>(pipeline: This, mesh: bool) -> Option<&'p HostPipeline> {
        if crate::pipeline::is_skipped(pipeline) {
            return None;
        }
        let Some(p) = crate::pipeline::host_pipeline(pipeline) else {
            #[cfg(feature = "diagnostics")]
            my_counter_shard().failed(PrepPath::Direct, PrepFailure::Pipeline);
            return None;
        };
        if p.compute || p.mesh != mesh {
            #[cfg(feature = "diagnostics")]
            my_counter_shard().failed(PrepPath::Direct, PrepFailure::Setup);
            once!(mesh, "draw: a draw or mesh dispatch with another kind of pipeline is dropped");
            return None;
        }
        Some(p)
    }

    /// Brings the host list up to date for a non-indexed draw or mesh dispatch,
    /// returning the resolved pipeline's rectangle mode to avoid a second lookup.
    fn prepare_for(&mut self, list: &HostList, mesh: bool) -> Option<crate::pipeline::host::RectMode> {
        let p = Self::direct_pipeline(self.pipeline as This, mesh)?;
        self.prepare_with(
            list,
            p,
            false,
            #[cfg(feature = "diagnostics")]
            PrepPath::Direct,
        )
        .then_some(p.rects)
    }

    /// Binds a pipeline the caller has already resolved and checked for the
    /// command's kind, including for indexed and indirect draws.
    fn prepare_with(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        indexed: bool,
        #[cfg(feature = "diagnostics")] path: PrepPath,
    ) -> bool {
        if p.rects != crate::pipeline::host::RectMode::None && self.topology != RECTANGLES {
            // Its geometry stage or zero-GS expansion assumes rectangle lists.
            once!("rectangle pipeline: drawn with another topology");
        }
        let p = self.quad_pipeline(p);
        if !self.bind(list, p, false) {
            #[cfg(feature = "diagnostics")]
            my_counter_shard().failed(path, PrepFailure::Bind);
            return false;
        }
        if !self.input_buffers(list, p.slots, indexed) {
            #[cfg(feature = "diagnostics")]
            my_counter_shard().failed(path, PrepFailure::Geometry);
            return false;
        }
        self.targets_used(list);
        #[cfg(feature = "diagnostics")]
        {
            use std::hash::{Hash, Hasher};
            let mut key = std::collections::hash_map::DefaultHasher::new();
            (&self.target_handles, self.depth_handle).hash(&mut key);
            crate::barriers::drawn(list, key.finish());
        }
        true
    }

    /// The vertex buffers the pipeline's input layout reads (`slots`) and,
    /// for an indexed draw, the index buffer, on the host list, each brought
    /// up to date when the list is submitted. Recorded where the title set
    /// them anew or what a recording rests on moved ([`InputKey`]); a draw
    /// that finds both as recorded notes its use of the copies and records
    /// nothing. Drop the draw if the index buffer has no host copy or
    /// any required input's first upload was refused.
    fn input_buffers(&mut self, list: &HostList, slots: u32, indexed: bool) -> bool {
        let l = &list.list;
        // Before the finds: a change they do not see moves the count after.
        let at = (list.refresh_key(), crate::descriptor::stage::seq(), crate::frame::current());
        let vertex_key = (at.0, at.1, at.2, slots);
        let index_key = (at.0, at.1, at.2, 0);
        let vertex_stands = self.input_vertex == Some(vertex_key);
        let index_stands = !indexed || self.input_index == Some(index_key);
        // What stands: its copies' use noted. In release builds, non-uploaded
        // copies already had `used_again()` stamped for `at.2` (this frame) on
        // the draw that recorded them and have no open write lock to track.
        for (index, shadow, address, len) in &self.input_copies {
            let (stands, who) = if *index { (indexed && index_stands, Who::Index) } else { (vertex_stands, Who::Vertex) };
            if stands && (cfg!(feature = "diagnostics") || shadow.has_uploaded()) {
                shadow.used_by(list, *address, *len, Ask::sized(who, *len));
            }
        }
        #[cfg(feature = "diagnostics")]
        INPUT_SETS[usize::from(vertex_stands && index_stands)].fetch_add(1, Ordering::Relaxed);
        if !vertex_stands {
            self.input_vertex = None;
            self.input_copies.retain(|c| c.0);
            // Whether every slot the layout reads got its host copy (one
            // without is asked again by the next draw).
            let mut whole = true;
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut count = 0;
            for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
                if slots & 1 << slot == 0 {
                    continue;
                }
                count = slot + 1;
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Ok(shadow) = self.memo.find_ref(v.address, u64::from(v.size), Asker::Vertex) else {
                    return false;
                };
                let Some(shadow) = shadow.cloned() else {
                    whole = false;
                    continue;
                };
                shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Vertex, u64::from(v.size)));
                *view = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size,
                    StrideInBytes: v.stride,
                };
                self.input_copies.push((false, shadow, v.address, u64::from(v.size)));
            }
            // SAFETY: an open list; the views name live host buffers.
            unsafe {
                if count > 0 {
                    l.IASetVertexBuffers(0, Some(&views[..count]));
                }
            }
            if whole {
                self.input_vertex = Some(vertex_key);
            }
        }
        if !index_stands {
            self.input_index = None;
            self.input_copies.retain(|c| !c.0);
            let v = self.index;
            let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Index) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Index, u64::from(v.size)));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
            self.input_copies.push((true, shadow, v.address, u64::from(v.size)));
            self.input_index = Some(index_key);
        }
        true
    }

    /// The render targets and the depth texture noted as the draw uses
    /// them (`HostList::uses`: the title's barriers have them in the
    /// layouts it needs), unless the list's last uses are as the last note
    /// of these targets left them.
    fn targets_used(&mut self, list: &HostList) {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        const RENDER_TARGET: u32 = 0x4;
        let depth_state = if self.depth == 0 { 0 } else { self.depth_state };
        if self.targets_noted == Some((list.uses_key(), depth_state)) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::TARGETS_SKIPPED, 1);
                self.check_targets(list, RENDER_TARGET, depth_state);
            }
            return;
        }
        for &t in &self.targets {
            crate::list::uses(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::uses(list, self.depth as This, depth_state);
        }
        self.targets_noted = Some((list.uses_key(), depth_state));
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::TARGETS_NOTED, 1);
    }

    /// Diagnostics builds, at skipped notes: each target and the
    /// depth texture looked up in the list's last uses; one whose last use
    /// is another than the draw's counted, the first 16 said.
    #[cfg(feature = "diagnostics")]
    fn check_targets(&self, list: &HostList, target_state: u32, depth_state: u32) {
        use crate::descriptor::host::drawstat;
        let wanted = self
            .targets
            .iter()
            .map(|&t| (t, target_state))
            .chain((self.depth != 0).then_some((self.depth, depth_state)));
        for (t, state) in wanted {
            let Some(copy) = crate::resource::host_copy_made(t as This) else { continue };
            drawstat::add(drawstat::TARGETS_COMPARED, 1);
            let want = crate::host::use_class(crate::host::legal_for(copy.flags(), state));
            let found = list.last_use(&copy);
            if found == Some(want) {
                continue;
            }
            drawstat::add(drawstat::TARGETS_DIFFERENT, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    texture = format_args!("{t:#x}"),
                    wanted = format_args!("{want:#x}"),
                    found = ?found,
                    key = ?list.uses_key(),
                    "bind path check: a draw skipped the note of its targets with a target last used otherwise (the \
                     first 16 are said)"
                );
            }
        }
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let _zone = larp_tracy::zone_fine!("draw: bind (pipeline, roots, tables)");
        // The pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left the list with state of its own.
        if list.pass_state_left() {
            self.mark_replay_needed(true);
        }
        if !compute {
            self.flush_replay(list);
        }
        if compute || crate::cardzones::draws_by_pipeline() {
            crate::cardzones::mark(list, p.pso.as_raw() as u64, || crate::cardzones::pipeline(p));
        } else {
            crate::cardzones::mark(list, self.targets_key | 2, || self.targets_name());
        }
        let l = &list.list;
        if CAST_USE_DIRTY.get() {
            CAST_USE.with_borrow_mut(CastUse::clear);
            CAST_USE_DIRTY.set(false);
        }
        #[cfg(feature = "diagnostics")]
        self.watch_picks(p, compute);
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if self.host_heaps != self.heaps {
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut count = 0;
            for heap in self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .filter_map(|&h| crate::descriptor::heap(h as This).host())
            {
                list.keep(&heap.heap);
                heaps[count] = Some(heap.heap.clone());
                count += 1;
            }
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps[..count]) };
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
            self.sent.begin(compute);
            let list_id = list.id();
            if self.kept_list != list_id {
                self.kept_list = list_id;
                self.kept_ptrs.clear();
                self.noted_pipelines.clear();
                self.kept_unk.clear();
            }
            // Root signatures shared by consecutive PSOs are already held.
            self.keep_unk(list, root, p.root_unk.as_ref());
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            let list_id = list.id();
            if self.kept_list != list_id {
                self.kept_list = list_id;
                self.kept_ptrs.clear();
                self.noted_pipelines.clear();
                self.kept_unk.clear();
            }
            // SAFETY: an open list and a live pipeline.
            let set_pipeline = || unsafe { l.SetPipelineState(&p.pso) };
            if let Some(trace) = &p.bind_trace {
                let (bind, elapsed_us) = if compute {
                    trace.measure(set_pipeline)
                } else {
                    trace_graphics_bind(list, list_id, p, trace, set_pipeline)
                };
                if elapsed_us >= trace.threshold_us {
                    tracing::info!(
                        elapsed_us,
                        bind,
                        kind = if compute { "compute" } else { "graphics" },
                        prewarmed = trace.prewarmed,
                        list = list_id,
                        pso = format_args!("{:p}", p.pso.as_raw()),
                        blob = %trace.blob,
                        shaders = %p.name,
                        "PSO bind: SetPipelineState"
                    );
                }
            } else {
                set_pipeline();
            }
            self.host_pipeline = p.pso.as_raw() as usize;
            if self.noted_pipelines.insert(self.host_pipeline) {
                list.used_pipeline(&p.name);
            }
            // The title may release the pipeline before it submits the list.
            self.keep_unk(list, self.host_pipeline, p.pso_unk.as_ref());
        }
        // Hoist per-draw invariant view-heap, live-serial, and epoch setup once
        // across all stages (VS/MS + PS) instead of repeating it 2–3× per draw.
        let (mut any_lists, mut any_promoted_srvs, mut any_promoted_views, mut any_promoted_cbvs) =
            (false, false, false, false);
        for s in &p.stages {
            any_lists |= s.plan.lists;
            any_promoted_srvs |= !s.promoted_srvs.is_empty();
            any_promoted_views |= !s.promoted_table_srvs.is_empty()
                || s.promoted_bundle.is_some()
                || !s.promoted_table_uavs.is_empty()
                || s.promoted_uav_bundle.is_some();
            any_promoted_cbvs |= !s.promoted_cbvs.is_empty();
        }
        let list_ctx = if any_lists || any_promoted_views {
            match self.heaps[0] {
                0 => None,
                h => {
                    let heap = crate::descriptor::heap(h as This);
                    heap.host().map(|host| {
                        let heap_key = std::ptr::from_ref(heap) as usize;
                        let staged_here = if self.last_staged_heap.0 == heap_key {
                            self.last_staged_heap.1
                        } else {
                            let here = crate::descriptor::stage::region_in(&host.heap);
                            self.last_staged_heap = (heap_key, here);
                            here
                        };
                        let live = self.live.begin();
                        self.seen.begin(list, live);
                        (heap, host, heap_key, staged_here, list.id(), self.live.serial())
                    })
                }
            }
        } else {
            None
        };
        let hoisted_epochs = if any_lists || any_promoted_srvs || any_promoted_views || any_promoted_cbvs {
            let refresh_key = list.refresh_key();
            let indirect_epoch = list.indirect_epoch();
            let stage_seq = crate::descriptor::stage::seq();
            self.seen.refreshes_now(list);
            self.seen.textures_now(list);
            self.seen.objects_now();
            if any_promoted_srvs {
                self.prepare_srv_cache(refresh_key, indirect_epoch, stage_seq);
            }
            if any_promoted_cbvs || any_promoted_srvs {
                self.prepare_cbv_cache(refresh_key, indirect_epoch, stage_seq);
            }
            Some((refresh_key, indirect_epoch, stage_seq))
        } else {
            None
        };
        #[cfg(feature = "diagnostics")]
        let promoted_cache_on = promoted_stage_cache_enabled() && !crate::shows::stale_any();
        #[cfg(not(feature = "diagnostics"))]
        let promoted_cache_on = promoted_stage_cache_enabled();
        let pso_raw = p.pso.as_raw() as usize;
        let mut writes_buffers = false;
        self.sent.sync_cbv_epoch(compute, list.indirect_epoch());
        for stage in &p.stages {
            let t = stage.translated();
            let plan = &stage.plan;
            // Diagnostics, with the fed heap's check: what the stage's roots
            // and tables ask of the fed heap is this program's.
            #[cfg(feature = "diagnostics")]
            let _fed = crate::heapfeed::Binding::stage(stage.shader.stage, &stage.shader.hash);
            #[cfg(feature = "diagnostics")]
            if plan.memory || plan.structures {
                crate::bvh::walker_bound(&stage.shader.hash);
            }
            if stage.walks_listed {
                crate::rt::walks_bound(&stage.shader.hash);
            }
            // Structures it picks from the view heap: kept for the list, or the dispatch is
            // dropped before the host side is ready.
            if stage.heap_structures && !crate::rt::heap_structures(list, &stage.shader.hash) {
                return false;
            }
            // A program that reads title memory by address and traces no host structure walks
            // the console's structures, which nothing builds: the dispatch is dropped
            // (`LARP_DROP_UNBUILT_RT=0` runs it).
            if plan.memory && !plan.structures && !crate::rt::walks_unbuilt(&stage.shader.hash) {
                return false;
            }
            STORES.set(t.stores);
            #[cfg(feature = "diagnostics")]
            crate::nullviews::begin();
            // A stage that reads a view descriptor through a table reads
            // its view tables through lists (`t<SLOT_TABLES>`).
            let mut made = std::mem::take(&mut self.scratch.made);
            made.clear();
            let list_view = if plan.lists {
                self.table_lists(list, t, plan, compute, list_ctx, &mut made)
            } else {
                #[cfg(feature = "diagnostics")]
                if !plan.table_used.is_empty() {
                    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_NONE, 1);
                }
                self.sampler_tables(list, &plan.table_used, compute);
                None
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::end(stage.shader.stage, &stage.shader.hash);
            STORES.set(true);
            if plan.lists && list_view.is_none() {
                self.scratch.made = made;
                once!(
                    "draw: dropped, its tables' lists could not be made (a table nothing described, no scratch memory, \
                     no free slot or a refused upload)"
                );
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = t.stores;
            writes_buffers |= writes;
            // Title memory by address: what the shader finds it by.
            let memory = if plan.memory {
                // A shader that stores only through its views declares no copy of title memory
                // by address written (every one was, each list: GBs a frame compared on the
                // CPU).
                let writes = writes && t.stores_by_address;
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    self.scratch.made = made;
                    once!("draw: dropped, its shader reads title memory by address and no view heap holds its views");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            let has_promoted_views = !stage.promoted_table_srvs.is_empty()
                || stage.promoted_bundle.is_some()
                || !stage.promoted_table_uavs.is_empty()
                || stage.promoted_uav_bundle.is_some();
            let promoted_read_only = stage.promoted_table_uavs.is_empty() && stage.promoted_uav_bundle.is_none();
            let promoted_total_args = stage.promoted_srvs.len()
                + stage.promoted_table_srvs.len()
                + usize::from(stage.promoted_bundle.is_some())
                + stage.promoted_cbvs.len();
            let stage_cache_eligible = promoted_cache_on
                && promoted_read_only
                && promoted_total_args > 0
                && promoted_total_args <= PROMOTED_STAGE_MAX_ARGS
                && (!has_promoted_views || list_ctx.is_some());
            let stage_ptr = std::ptr::from_ref(stage) as usize;
            let mut promoted_srv_shifts = 0u32;
            let mut cached_promoted_slot: Option<(usize, usize)> = None;
            let mut pending_cache: Option<PendingStage> = None;
            if stage_cache_eligible
                && let Some((refresh_key, indirect_epoch, stage_seq)) = hoisted_epochs
            {
                let texture_writes = list.texture_writes();
                let epoch = self.promoted_stage_cache.begin_stage(PromotedStageEpoch {
                    list_id: refresh_key.0,
                    refresh_epoch: refresh_key.1,
                    indirect_epoch,
                    stage_seq,
                    texture_writes,
                    objects_emptied: self.seen.objects_emptied,
                    live_serial: list_ctx.map_or(0, |c| c.5),
                    heap_key: list_ctx.map_or(self.heaps[0], |c| c.2),
                    ..Default::default()
                });
                let roots = if compute { &self.compute } else { &self.graphics };
                let table_slots = &self.table_slots[usize::from(compute)];
                if let Some((set_idx, way_idx)) =
                    self.promoted_stage_cache.lookup(stage_ptr, pso_raw, compute, roots, table_slots)
                {
                    let entry = self.promoted_stage_cache.entry(set_idx, way_idx);
                    promoted_srv_shifts = entry.promoted_srv_shifts;
                    let srv_table_len = usize::from(entry.srv_table_len);
                    let args = &entry.args;
                    for arg in &args[..srv_table_len] {
                        // SAFETY: cached live GPU VA / descriptor table handle validated against current epochs.
                        unsafe { self.sent.set(list, compute, arg.param, arg.kind, arg.value) };
                    }
                    cached_promoted_slot = Some((set_idx, way_idx));
                } else if let Some((tables, table_count)) =
                    collect_promoted_table_slots(stage, roots, table_slots)
                {
                    pending_cache = Some(PendingStage::new(epoch, tables, table_count));
                }
            }
            if cached_promoted_slot.is_none() {
                self.snapshot_promoted_tables(list_ctx.map(|(heap, ..)| heap), compute, stage);
                if !stage.promoted_srvs.is_empty() {
                    for &(srv_idx, table_slot, entry, max_bytes, param) in &stage.promoted_srvs {
                        let mut steady = true;
                        let Ok((gpu, bias)) =
                            self.promoted_srv_gpu(list, compute, table_slot, entry, max_bytes, &mut steady)
                        else {
                            self.scratch.made = made;
                            return false;
                        };
                        promoted_srv_shifts |= ((bias >> 2) & 3) << (2 * u32::from(srv_idx));
                        if let Some(pending) = &mut pending_cache {
                            pending.push(PromotedStageArg { value: gpu, param, kind: Arg::Srv }, steady);
                        }
                        // SAFETY: an open list; `gpu` is 16-byte aligned in live memory
                        // with at least `max_bytes` valid bytes (or zero-padded tail).
                        unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                    }
                }
                if has_promoted_views {
                    let Some((heap, host, heap_key, staged_here, _, _)) = list_ctx else {
                        self.scratch.made = made;
                        once!("draw: dropped, a stage binds promoted table SRVs without a bound view heap");
                        return false;
                    };
                    self.seen.textures_now(list);
                    if let Some((refresh_key, _, stage_seq)) = hoisted_epochs {
                        self.prepare_table_srv_cache(refresh_key, stage_seq, crate::descriptor::stage::moved());
                    }
                    for &(shift_idx, table_slot, entry, encoded_shape, param) in &stage.promoted_table_srvs {
                        let mut steady = true;
                        let Some((handle, bias)) = self
                            .promoted_table_view_slot(
                                list,
                                host,
                                heap,
                                heap_key,
                                staged_here,
                                compute,
                                table_slot,
                                entry,
                                encoded_shape,
                                ResourceType::Srv,
                                &mut steady,
                            )
                            .map(|(slot, bias)| (host.gpu_handle(slot), bias))
                        else {
                            self.scratch.made = made;
                            once!("draw: dropped, no free dynamic descriptor slot for promoted table SRV");
                            return false;
                        };
                        if shift_idx != 0xFF {
                            promoted_srv_shifts |= ((bias >> 2) & 3) << (2 * u32::from(shift_idx));
                        }
                        if let Some(pending) = &mut pending_cache {
                            pending.push(PromotedStageArg { value: handle.ptr, param, kind: Arg::Table }, steady);
                        }
                        // SAFETY: an open list; `handle` points into the bound shader-visible
                        // view heap at a shape-verified live (or null) SRV descriptor.
                        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
                    }
                    if let Some(bundle) = &stage.promoted_bundle {
                        let mut steady = true;
                        let Some(first) = self.promoted_bundle_slot(
                            list,
                            host,
                            heap,
                            heap_key,
                            staged_here,
                            compute,
                            bundle,
                            ResourceType::Srv,
                            &mut promoted_srv_shifts,
                            &mut steady,
                        ) else {
                            self.scratch.made = made;
                            once!("draw: dropped, no free dynamic descriptor slots for a bundle of promoted table SRVs");
                            return false;
                        };
                        let handle_ptr = host.gpu_handle(first).ptr;
                        if let Some(pending) = &mut pending_cache {
                            pending.push(PromotedStageArg { value: handle_ptr, param: bundle.param, kind: Arg::Table }, steady);
                        }
                        // SAFETY: an open list; `bundle.count` consecutive slots of the
                        // bound view heap, each a shape-verified live (or null) SRV.
                        unsafe { self.sent.set(list, compute, bundle.param, Arg::Table, handle_ptr) };
                    }
                    for &(shift_idx, table_slot, entry, encoded_shape, param) in &stage.promoted_table_uavs {
                        let mut unused_steady = false;
                        let Some((slot, bias)) = self.promoted_table_view_slot(
                            list,
                            host,
                            heap,
                            heap_key,
                            staged_here,
                            compute,
                            table_slot,
                            entry,
                            encoded_shape,
                            ResourceType::Uav,
                            &mut unused_steady,
                        ) else {
                            self.scratch.made = made;
                            once!("draw: dropped, no free dynamic descriptor slot for promoted table UAV");
                            return false;
                        };
                        if shift_idx != 0xFF {
                            promoted_srv_shifts |= ((bias >> 2) & 3) << (2 * u32::from(shift_idx));
                        }
                        inc_promoted_more(UAV_BOUND, 1);
                        // SAFETY: an open list; a slot of the bound view heap that holds
                        // a UAV of the shader's dimension, or a null one.
                        unsafe { self.sent.set(list, compute, param, Arg::Table, host.gpu_handle(slot).ptr) };
                    }
                    if let Some(uav_bundle) = &stage.promoted_uav_bundle {
                        let mut unused_steady = false;
                        let Some(first) = self.promoted_bundle_slot(
                            list,
                            host,
                            heap,
                            heap_key,
                            staged_here,
                            compute,
                            uav_bundle,
                            ResourceType::Uav,
                            &mut promoted_srv_shifts,
                            &mut unused_steady,
                        ) else {
                            self.scratch.made = made;
                            once!("draw: dropped, no free dynamic descriptor slots for a bundle of promoted table UAVs");
                            return false;
                        };
                        inc_promoted_more(UAV_BOUND, uav_bundle.entries.len() as u64);
                        // SAFETY: an open list; `uav_bundle.count` consecutive slots of the
                        // bound view heap, each a shape-verified live (or null) UAV.
                        unsafe { self.sent.set(list, compute, uav_bundle.param, Arg::Table, host.gpu_handle(first).ptr) };
                    }
                }
            }
            // The promoted sampler tables: the bound host sampler heap from
            // the title's table on (its slots are the title's own).
            for &(table_slot, first, count, param) in &stage.promoted_samplers {
                let Some(handle) = self.promoted_sampler_table_gpu(compute, table_slot, first, count) else {
                    self.scratch.made = made;
                    once!("draw: dropped, a stage binds a promoted sampler table without a bound sampler heap");
                    return false;
                };
                // SAFETY: an open list; `count` slots inside the bound sampler heap.
                unsafe { self.sent.set(list, compute, param, Arg::Table, handle) };
            }
            if let Some((param, dwords)) = stage.user_data {
                let dwords = dwords as usize;
                let mut stack_values = [0u32; 64];
                let mut heap_values = if dwords > stack_values.len() {
                    let mut v = std::mem::take(&mut self.scratch.values);
                    v.clear();
                    v.resize(dwords, 0);
                    Some(v)
                } else {
                    None
                };
                let values: &mut [u32] = match heap_values.as_mut() {
                    Some(v) => v.as_mut_slice(),
                    None => &mut stack_values[..dwords],
                };
                for u in &t.host.user_data {
                    if u.root == RootType::Other(larp_shader::emit::USER_PROMOTED_SRV_SHIFTS) {
                        values[u.index as usize] = promoted_srv_shifts;
                        continue;
                    }
                    if u.root == RootType::Other(larp_shader::emit::USER_VIEW_BIAS) {
                        let roots = if compute { &self.compute } else { &self.graphics };
                        let Ok(bias) = view_bias(roots, &self.upload_blocks, u.slot, |a| {
                            Ok(self.memo.find_ref(a, 1, Asker::ViewBias)?.map(|s| (s.offset(a) & 15) as u32))
                        }) else {
                            if let Some(v) = heap_values {
                                self.scratch.values = v;
                            }
                            self.scratch.made = made;
                            return false;
                        };
                        values[u.index as usize] = bias;
                        continue;
                    }
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let listed = if u.root == RootType::Table {
                        made.iter().find(|m| m.0 == u.slot)
                    } else {
                        None
                    };
                    values[u.index as usize] = match listed {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe { self.sent.constants(list, compute, param, values) };
                if let Some(v) = heap_values {
                    self.scratch.values = v;
                }
            }
            self.scratch.made = made;
            // The instance arrays of the top levels bound to the structure views (`crate::rt`).
            let mut arrays = [None; larp_shader::emit::sites::RTAS_VIEWS as usize];
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == larp_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe { self.sent.set(list, compute, param, Arg::Srv, m.directory) };
                        }
                        continue;
                    }
                    if srv && larp_shader::emit::sites::is_rtas_slot(slot) {
                        // Ours: the host top level of the structure view the shader's
                        // query traces (`crate::rt`).
                        let k = u32::from(slot - larp_shader::emit::sites::SLOT_RTAS);
                        let title = plan.structure_user[k as usize]
                            .and_then(|(slot, dword)| self.structure_view_address(compute, slot, dword));
                        let Some((gpu, array)) = crate::rt::structure(list, title, &stage.shader.hash, k) else {
                            return false;
                        };
                        // (its instance array, from the same look-up, for `u<SLOT_INSTANCES + k>`)
                        arrays[k as usize] = Some(array);
                        // SAFETY: an open list; the structure lives while the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_TABLES {
                        // Ours: the stage's table lists, a one-view table of
                        // the scratch chunk that holds them.
                        if let Some(handle) = list_view {
                            // SAFETY: an open list; the slot is in the bound
                            // view heap and the list holds the chunk.
                            unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                            None => once!("view heap: a shader picks buffers from one that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_SHIFTS {
                        // Ours, not the title's: the bytes each raw buffer
                        // view of the bound view heap begins before the
                        // title's view, which the shader adds to its offsets.
                        match self.view_shifts(list) {
                            // SAFETY: an open list; the list holds the table.
                            Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                            None => once!("view heap: a shader reads buffers through one that is not set"),
                        }
                        continue;
                    }
                    let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "root view: a shader reads one the title did not set");
                        // A root view left unset is undefined: zeros.
                        if srv && !root_srv_at(&mut self.sent, list, None, param, compute) {
                            return false;
                        }
                        continue;
                    };
                    if srv {
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::clear();
                        // The shader adds the bytes a raw view begins early by.
                        let Ok(gpu) = self.root_srv(list, address, size, plan.biased(slot)) else {
                            return false;
                        };
                        if !root_srv_at(&mut self.sent, list, gpu, param, compute) {
                            return false;
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
                        continue;
                    }
                    // A constant buffer view inside a block the list handed
                    // out: the block's bytes (on 256 bytes of it only).
                    let block = (!self.upload_blocks.is_empty())
                        .then(|| self.upload_view(list, address))
                        .flatten()
                        .map(|(_, gpu)| gpu)
                        .filter(|gpu| gpu % 256 == 0);
                    let gpu = match block {
                        Some(gpu) => gpu,
                        None => match root_view(list, &mut self.memo, address, size) {
                            Ok(Some(gpu)) => gpu,
                            Ok(None) => continue,
                            Err(_) => return false,
                        },
                    };
                    // SAFETY: an open list; the address is in live memory.
                    unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
                }
            }
            if !stage.promoted_cbvs.is_empty() {
                if let Some((set_idx, way_idx)) = cached_promoted_slot {
                    let entry = self.promoted_stage_cache.entry(set_idx, way_idx);
                    let start = usize::from(entry.srv_table_len);
                    let end = usize::from(entry.total_len);
                    let args = &entry.args;
                    for arg in &args[start..end] {
                        // SAFETY: cached 256-byte aligned CBV VA validated against current epochs.
                        unsafe { self.sent.set(list, compute, arg.param, arg.kind, arg.value) };
                    }
                } else {
                    for &(table_slot, entry, param) in &stage.promoted_cbvs {
                        let mut steady = true;
                        let Ok(gpu) = self.promoted_cbv_gpu_tracked(list, compute, table_slot, entry, &mut steady) else {
                            return false;
                        };
                        if let Some(pending) = &mut pending_cache {
                            pending.push(PromotedStageArg { value: gpu, param, kind: Arg::Cbv }, steady);
                        }
                        // SAFETY: an open list; the GPU VA is 256-byte aligned in live memory.
                        unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
                    }
                }
            }
            if let Some(pending) = &pending_cache {
                self.promoted_stage_cache.finish(
                    pending,
                    promoted_srv_shifts,
                    stage_ptr,
                    pso_raw,
                    compute,
                    list.texture_writes(),
                    crate::descriptor::stage::moved(),
                );
            }
            for &(slot, param) in &stage.root_uavs {
                if crate::rt::is_positions_slot(slot) {
                    // Ours: the positions' pool, or the instance array of the top level bound
                    // to structure view k (`crate::rt`; a replacement that declares positions).
                    let gpu = match crate::rt::instances_view(slot) {
                        Some(k) => arrays[k],
                        None => crate::rt::pool(),
                    };
                    let Some(gpu) = gpu else {
                        once!(slot, "dispatch: dropped, its shader reads positions the host side does not have (or its structure view is not bound)");
                        return false;
                    };
                    // SAFETY: an open list; the pool lives as long as the process, the array
                    // while the list holds it.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == larp_shader::emit::sites::SLOT_RT_COUNTS {
                    // Ours: comparison mode's counters (`crate::rt`).
                    let Some(gpu) = crate::rt::counters() else { return false };
                    // SAFETY: an open list; the buffer lives as long as the process.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == larp_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Uav, m.faults) };
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address, _)) => Some(address),
                    _ => {
                        once!(slot, "root view: a shader writes through one the title did not set");
                        None
                    }
                };
                #[cfg(feature = "diagnostics")]
                crate::nullviews::clear();
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
                #[cfg(feature = "diagnostics")]
                crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
            }
        }
        // Every stage binds snapshots from before this draw's writes. Only
        // advance after the last CBV/SRV lookup, so none survive into the
        // next draw. Dispatch advances its epoch when recorded.
        if writes_buffers && !compute {
            list.bump_indirect_epoch();
        }
        #[cfg(feature = "diagnostics")]
        if CAST_USE.with_borrow(|c| c.both) {
            crate::formatviews::both_ways(&p.name);
        }
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer.
    fn root_uav(&mut self, list: &HostList, address: Option<u64>, param: u32, compute: bool, writes: bool) -> bool {
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::used(true, a, 0, len, s.left(a));
            s.refresh(list, a, len, Ask::sizeless(Who::RootUav));
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("draw: dropped, a root UAV without a bound view heap");
            return false;
        };
        let heap_key = std::ptr::from_ref(heap) as usize;
        let Some((index, shadow)) = root_uav_slot(
            &mut self.root_uav_slots,
            heap_key,
            address,
            |a| Ok(self.memo.find_ref(a, 1, Asker::RootSrv)?.cloned()),
            |view| {
                let index = host.dynamic(1)?;
                #[cfg(feature = "diagnostics")]
                crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SLOTS_ROOT_UAVS, 1);
                self.dynamic.push((heap_key, index, 1));
                if let Some((a, s)) = view {
                    let offset = s.offset(a);
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`larp_shader::emit::USER_VIEW_BIAS`).
                    let bias = offset & 15;
                    let len = s.left(a);
                    host.raw_uav_at(index, &s.buffer, offset - bias, len + bias);
                } else {
                    host.null_raw_uav_at(index);
                }
                Some(index)
            },
        ) else {
            return false;
        };
        if let Some((a, s)) = address.zip(shadow.as_ref()) {
            ready(a, s);
        }
        let handle = host.gpu_handle(*index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
        true
    }

    /// The host address a root SRV at `address` is bound at
    /// ([`root_srv_at`]): of its bytes in a block the list handed out
    /// (`UploadBlock`: the block's bytes in this host list's upload memory,
    /// no copy of title memory, nothing to bring up to date), or in the
    /// title buffer's host copy, brought up to date and held by the list
    /// ([`refresh_root_srv`]); from the 16 bytes below for a shader that
    /// adds the rest (`larp_shader::emit::USER_VIEW_BIAS`). None, for
    /// zeros: a null address, no host copy, or an address not on 16 bytes
    /// of a shader that adds nothing (its every read would be shifted).
    ///
    /// A root descriptor, not a view: the title binds a root SRV at every
    /// draw by its address alone, and a descriptor is that address in the
    /// host copy, with no slot taken and no view made for a bind. Nothing
    /// bounds the shader's reads; the copy reaches to its buffer's end.
    /// shortcut: a root view has no size; without the engine's
    /// (`crate::rootsize`) all that is left of its buffer is brought up to
    /// date. (Root views were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
    /// streams of a cutscene frame reach further, and what lay past the
    /// first megabyte was never brought up to date - meshes without bodies,
    /// exploded triangles.)
    fn root_srv(&mut self, list: &HostList, address: u64, size: u64, biased: bool) -> Lookup<u64> {
        #[cfg(feature = "diagnostics")]
        let null = |why: u8| {
            crate::nullviews::path(crate::nullviews::PATH_ROOT);
            crate::nullviews::made_null(why);
        };
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::buffer_null;
        if crate::shadow::in_null_page(address) {
            return Ok(None);
        }
        let (gpu, offset) = if self.in_upload_block(address) {
            let Some((offset, gpu)) = self.upload_view(list, address) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return Ok(None);
            };
            (gpu, offset)
        } else {
            let Some(s) = self.memo.find_ref(address, 1, Asker::RootSrv)? else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return Ok(None);
            };
            refresh_root_srv(list, s, address, size, s.left(address));
            (s.gpu(address), s.offset(address))
        };
        Ok(match (biased, offset & 15) {
            (true, bias) => Some(gpu - bias),
            (false, 0) => Some(gpu),
            (false, _) => {
                once!(address = format_args!("{address:#x}"), "root SRV: not on 16 bytes, it reads zeros");
                #[cfg(feature = "diagnostics")]
                null(buffer_null::ROOT_OFF_16);
                None
            }
        })
    }

    /// For a shader that reads buffers through descriptors from tables or
    /// the view heap: the GPU address of the bound view heap's table of raw
    /// view shifts by host slot (`larp_shader::emit::SLOT_SHIFTS`), held
    /// by `list`.
    fn view_shifts(&mut self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.shifts_gpu()?;
        let asked = (list.id(), gpu);
        if self.heap_tables[1] == asked {
            return Some(gpu);
        }
        self.heap_tables[1] = asked;
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.shifts_buffer()
            && list.first_use(buffer.as_raw() as usize)
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let _zone = larp_tracy::zone_fine!("draw: heap buffer views pass");
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        let asked = (list.id(), gpu);
        if self.heap_tables[0] == asked {
            return Some(gpu);
        }
        self.heap_tables[0] = asked;
        // The sweep is once per list, but every bound table must live until
        // execution, including a second heap bound after the first sweep.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame.
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        // Publish the frame stamp only after all descriptor updates and refresh
        // requests are recorded so concurrent list recorders on the same frame
        // never skip the pass before refreshes are queued (larp #5504).
        struct HeapPass<'a> {
            completed: &'a AtomicU64,
            stamp: u64,
            _lock: std::sync::MutexGuard<'a, ()>,
        }
        impl<'a> HeapPass<'a> {
            fn begin(completed: &'a AtomicU64, lock: &'a std::sync::Mutex<()>, frame: u64) -> Option<Self> {
                let stamp = frame.saturating_add(1);
                if completed.load(Ordering::Acquire) >= stamp {
                    return None;
                }
                let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                (completed.load(Ordering::Relaxed) < stamp).then_some(Self { completed, stamp, _lock: guard })
            }
            fn finish(self) {
                self.completed.store(self.stamp, Ordering::Release);
            }
        }
        static FRAME: AtomicU64 = AtomicU64::new(0);
        static WHOLE_PASS: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let frame = crate::frame::current();
        let Some(pass) = HeapPass::begin(&FRAME, &WHOLE_PASS, frame) else {
            return Some(gpu);
        };
        let started = std::time::Instant::now();
        // Diagnostics: the pass is a phase of its own (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::HeapPass);
        // Per host heap: what each slot's buffer view reads, kept from pass
        // to pass ([`Picks`]; to look at all 83,000 slots takes 0.1 s at
        // best). A pass looks again at the slots something named since the
        // last one: the title wrote the slot (`HostHeap::buffer_changes`),
        // a release ended its view (`descriptor::ended_in`), or the host
        // copies of its memory changed (`descriptor::stage::changes_in`).
        // At a heap's first pass, and after more releases or changes than
        // their logs keep, it looks at all of them.
        let mut kept = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = kept
            .get_or_insert_with(Default::default)
            .entry(std::ptr::from_ref(host) as usize)
            .or_default();
        // The counts before anything is resolved: what this pass finds
        // shows every change and release up to them, and a later one names
        // its slots at the next pass.
        let seq = crate::descriptor::stage::seq();
        let ended = crate::descriptor::ended_count();
        let changes = crate::descriptor::stage::changes_in(picks.seq, seq);
        let entries = crate::descriptor::ended_in(picks.ended, ended);
        let mut slots = host.buffer_changes();
        let mut why = [0u64; 5];
        let all = match (picks.passes, changes, entries) {
            (1.., Some(changes), Some(entries)) => {
                let written = slots.len();
                for entry in entries {
                    slots.extend(picks.by_entry.range((entry, 0)..=(entry, u32::MAX)).map(|&(_, slot)| slot));
                }
                let released = slots.len();
                if !changes.is_empty() {
                    let changes = joined(changes);
                    picks.slots_meeting(&changes, &mut slots);
                }
                why[0] = written as u64;
                why[1] = (released - written) as u64;
                why[2] = (slots.len() - released) as u64;
                false
            }
            _ => {
                slots.extend(host.buffer_slots());
                slots.extend(picks.slots.keys().copied());
                true
            }
        };
        slots.sort_unstable();
        slots.dedup();
        if all {
            why[3] = slots.len() as u64;
        }
        picks.seq = seq;
        picks.ended = ended;
        picks.passes += 1;
        // In a diagnostics build, the sweep: a share of the heap's buffer
        // slots at every pass, named or not, so that each is looked at once
        // in `SWEEP_PASSES` passes. It checks the events above: a slot it
        // finds changed that none of them named is counted and said
        // (`HEAP_SWEEP_FOUND`), and brought up to date as a named one is.
        // (One run: none found in 45 reports, 16,000 slots swept a frame.)
        // Without it a slot is looked at when an event names it, and at no
        // other time.
        #[cfg(feature = "diagnostics")]
        let named = slots.len();
        #[cfg(feature = "diagnostics")]
        if !all {
            let share = host.buffer_slot_count().div_ceil(SWEEP_PASSES);
            let swept = host.buffer_slots_from(picks.cursor, share);
            picks.cursor = match swept.last() {
                Some(&last) if swept.len() == share => last.saturating_add(1),
                _ => 0,
            };
            for slot in swept {
                if slots[..named].binary_search(&slot).is_err() {
                    slots.push(slot);
                }
            }
            why[4] = (slots.len() - named) as u64;
        }
        for (count, n) in HEAP_PASS_WHY.iter().zip(why) {
            count.fetch_add(n, Ordering::Relaxed);
        }
        // Whether the device was there before the pass: a view that removes
        // it is named below.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
        for (n, &index) in slots.iter().enumerate() {
            // For a slot of the sweep's share: whether the title wrote it
            // since the pass began, and the counts now. Taken before the
            // look, which may make a copy itself.
            #[cfg(feature = "diagnostics")]
            let swept = (n >= named)
                .then(|| (host.buffer_changed(index), crate::descriptor::stage::seq(), crate::descriptor::ended_count()));
            let handle = heap.handle(index);
            let mirrored = handle.map_or(Mirrored::Resolved(None), |handle| host.mirror_for_heap_pass(index, handle));
            picks.refresh(index, mirrored, |_picks, view| {
                let now = match (&view, handle) {
                    (Some(view), Some(handle)) => {
                        // Every 64 views while the device lives (a cheap query).
                        if alive
                            && n % 64 == 63
                            && let Some(why) = crate::descriptor::host::device_removed()
                        {
                            alive = false;
                            GONE.store(true, Ordering::Relaxed);
                            let last: Vec<String> = slots[n - 63..=n]
                                .iter()
                                .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                                .map(|s| s.chars().take(200).collect())
                                .collect();
                            tracing::error!(why, slot = index, "host device: removed while buffer views of the heap were made; one of: {last:#?}");
                            crate::host::log_removal_context();
                        }
                        // The copy the slot shows (`buffer_copy`), not the one
                        // the view's range alone would find.
                        crate::descriptor::host::buffer_copy_watched(view).ok().flatten().map(|(found, watch)| {
                            let copy = found.map(|(shadow, address, len)| {
                                #[cfg(feature = "diagnostics")]
                                if host.shows(index, &shadow.buffer) == Some(false) {
                                    HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                                }
                                (shadow.shared(), address, address + len)
                            });
                            Picked { copy, watch, entry: crate::descriptor::entry_at(handle) }
                        })
                    }
                    _ => None,
                };
                #[cfg(feature = "diagnostics")]
                if let Some((written, seq_then, ended_then)) = swept
                    && let before = _picks.slots.get(&index)
                    && let Some(what) = Picks::unheard(before, view.is_some(), now.as_ref())
                    && !written
                {
                    // Named since the pass began, for the next pass: by a
                    // change of the copies of its memory, or by a release that
                    // ended its view. (A log that lost some counts as naming.)
                    let watches = [before.map(|p| p.watch), now.as_ref().map(|p| p.watch)];
                    let changed = crate::descriptor::stage::changes_in(seq, seq_then).is_none_or(|told| {
                        let told = joined(told);
                        watches.iter().flatten().any(|watch| meets(&told, *watch))
                    });
                    let released = crate::descriptor::ended_in(ended, ended_then)
                        .is_none_or(|gone| before.and_then(|p| p.entry).is_some_and(|entry| gone.contains(&entry)));
                    if !changed && !released {
                        HEAP_SWEEP_FOUND[what].fetch_add(1, Ordering::Relaxed);
                        static SAID: AtomicU64 = AtomicU64::new(0);
                        if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
                            const WHAT: [&str; 5] = [
                                "its view had ended",
                                "its memory has no copy any more",
                                "its memory has a copy where it had none",
                                "its memory has another copy",
                                "its view reads another range of the same copy",
                            ];
                            let text: String =
                                view.as_ref().map(|v| format!("{v:?}")).unwrap_or_default().chars().take(200).collect();
                            tracing::warn!(
                                slot = index,
                                found = WHAT[what],
                                watched = ?before.map(|p| format!("{:#x}..{:#x}", p.watch.0, p.watch.1)),
                                entry = ?before.and_then(|p| p.entry),
                                view = %text,
                                "buffer views picked by index: the sweep found a slot changed that no event had named (the \
                                 first 32 are said)"
                            );
                        }
                    }
                }
                now
            });
        }
        // Per host copy, the span its picked views cover ([`Picks`]' own).
        let views = picks.views;
        let spans = picks.published_spans();
        drop(kept);
        // The pass itself is gated to once per frame above, so every copy's
        // span is already refreshed at most once a frame (including unwatched
        // memory, which must be refreshed every frame so streamed geometry is
        // never drawn from stale buffers).
        let needs_owned_use = |shadow: &crate::shadow::Shadow| {
            cfg!(feature = "diagnostics") || shadow.fed() || shadow.has_uploaded()
        };
        let mut held_fallback = false;
        list.defer_refresh_batch(|batch| {
            for (shadow, from, to) in spans.iter() {
                if shadow.only_held() {
                    if needs_owned_use(shadow) {
                        held_fallback = true;
                    } else {
                        batch.hold_plain(shadow);
                    }
                } else {
                    let len = to - from;
                    batch.refresh(shadow, *from, len, Ask::sized(Who::HeapViews, len));
                }
            }
        });
        if held_fallback {
            for (shadow, from, to) in spans.iter() {
                if shadow.only_held() && needs_owned_use(shadow) {
                    shadow.owned_use(list, *from, to - from, Ask::sized(Who::HeapViews, to - from));
                }
            }
        }
        pass.finish();
        HEAP_PASS_VIEWS[0].fetch_add(slots.len() as u64, Ordering::Relaxed);
        HEAP_PASS_VIEWS[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            let bytes: u64 = spans.iter().map(|s| s.2 - s.1).sum();
            tracing::debug!(
                slots = slots.len(),
                views,
                copies = spans.len(),
                mb = bytes >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views picked by index: those of the heap made ready"
            );
        }
        Some(gpu)
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written.
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a, size) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        if *size != 0 {
                            let _ = write!(text, " of {size} bytes");
                        }
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Diagnostics: a draw, dispatch or indirect execution was recorded
    /// into `list` (`compute`: with the compute roots). Its unordered access
    /// views ([`State::view_keys`]) are compared with those bound earlier in
    /// the host list (`crate::barriers` counts):
    /// - `indirect`, an indirect execution of the title's record: `None`
    ///   when clamped, else the record's range. As
    ///   [`crate::barriers::Execution`] has it: the record in a view bound
    ///   earlier in the list, and
    ///   whether a title barrier ordering execute-indirect stands after the
    ///   last such bind; or bound nowhere earlier in it.
    /// - Whether a command that may store bound one of the views earlier in
    ///   the list with no barrier call since: on the host nothing orders the
    ///   two (texture transitions the layer records at binds are not
    ///   counted as barrier calls: an upper bound).
    #[cfg(feature = "diagnostics")]
    fn note_views(&mut self, list: &HostList, compute: bool, indirect: Option<Option<(u64, u64)>>) {
        let (calls, ordering) = crate::barriers::epochs(list);
        let id = list.id();
        let mut views = std::mem::take(&mut self.views);
        if views.list != id {
            views.bound.clear();
            views.indirect = false;
            views.list = id;
        }
        views.keys.clear();
        let stores = self.view_keys(compute, &mut views.keys);
        if let Some(record) = indirect {
            use crate::barriers::Execution;
            let first = !std::mem::replace(&mut views.indirect, true);
            let e = match record {
                None => Execution::Clamped,
                Some((at, len)) => {
                    let r = ViewKey::Range(at, at.saturating_add(len.max(1)));
                    match views.bound.iter().filter(|b| b.key.meets(&r)).map(|b| b.ordering).max() {
                        Some(last) => Execution::Bound(last < ordering),
                        None => Execution::Elsewhere,
                    }
                }
            };
            crate::barriers::execution(e, first);
        }
        if views.keys.iter().any(|k| views.bound.iter().any(|b| b.stored == Some(calls) && b.key.meets(k))) {
            crate::barriers::unordered(indirect.is_some());
        }
        let Views { bound, keys, .. } = &mut views;
        for k in keys.iter() {
            match bound.iter_mut().find(|b| b.key == *k) {
                Some(b) => {
                    b.ordering = ordering;
                    if stores {
                        b.stored = Some(calls);
                    }
                }
                None => bound.push(Bound { key: *k, ordering, stored: stores.then_some(calls) }),
            }
        }
        self.views = views;
    }

    /// Diagnostics: the unordered access views the bound pipeline's stages
    /// name, into `keys`: root views by the title's address and the size
    /// its setter stored (4 bytes when none), the first view of each table
    /// entry the program reads as unordered access (buffers by the range
    /// they view, textures by resource); the layer's own slots and the views
    /// a program picks from the heap by index are not seen. Whether a stage
    /// may store.
    #[cfg(feature = "diagnostics")]
    fn view_keys(&self, compute: bool, keys: &mut Vec<ViewKey>) -> bool {
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return false;
        };
        let roots = self.roots_ref(compute);
        let mut stores = false;
        for stage in &p.stages {
            let t = stage.translated();
            stores |= t.stores || t.stores_images;
            for &(slot, _) in &stage.root_uavs {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                if let Some(&Root::View(address, size)) = roots.get(usize::from(slot)) {
                    keys.push(ViewKey::Range(address, address.saturating_add(size.max(4))));
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav) {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let key = match (crate::descriptor::host::buffer_range(&view), &view) {
                    (Some((at, len)), _) => ViewKey::Range(at, at.saturating_add(len.max(1))),
                    (None, View::Unordered(r, _, desc)) => match crate::resource::buffer_bytes(*r as This) {
                        Some((base, size)) if desc.is_none() => {
                            ViewKey::Range(base as u64, (base as u64).saturating_add(size.max(1)))
                        }
                        _ => ViewKey::Texture(*r),
                    },
                    (None, View::Placed(true, _, desc)) => {
                        ViewKey::Texture((u64::from(desc[10]) | u64::from(desc[11]) << 32) as usize)
                    }
                    _ => continue,
                };
                keys.push(key);
            }
        }
        stores
    }

    /// Runs a dispatch on the host. `threads`: x, y and z count threads
    /// (`DispatchX` with the hardware's `USE_THREAD_DIMENSIONS`), else
    /// thread groups.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, threads: bool) {
        self.rect_indirect_cache = None;
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The console's structure builder never runs (`crate::bvh`): reached only with its
        // calls not hooked.
        if crate::pipeline::is_builder(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            once!("ray-tracing structure builder: a stage of the console's is dispatched (its calls are not hooked), not run");
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why_of(
                self.pipeline as This,
                "a stage of the console's ray-tracing structure builder, which never runs".to_owned(),
            );
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "dispatch: dropped, no host pipeline"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                my_counter_shard().failed(PrepPath::Direct, PrepFailure::Pipeline);
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("dispatch: dropped, with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            #[cfg(feature = "diagnostics")]
            my_counter_shard().failed(PrepPath::Direct, PrepFailure::Bind);
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        self.observe_rr_dispatch(p);
        let asked = [x, y, z];
        let [x, y, z] = if threads { groups_of(p, asked) } else { asked };
        #[cfg(feature = "diagnostics")]
        if threads {
            let all = |n: [u32; 3]| n.iter().map(|n| u64::from(*n)).product();
            crate::list::note_dispatch_x(all(asked), all([x, y, z]));
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("dispatch"));
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, true, || format!("dispatch {x}x{y}x{z}"));
        list.note_gpu_commands(|| {
            p.stages.first().is_some_and(|stage| {
                let shader = stage.translated();
                if crate::host::twin_versioning() {
                    // Non-replaced compute shaders that write only buffers (`!stores_images`)
                    // cannot alter any depth texture or colour twin (`RWTexture2D`).
                    !(shader.replaced || shader.stores_images)
                } else {
                    !(shader.replaced || shader.stores || shader.stores_images)
                }
            })
        });
        list.bump_indirect_epoch();
        match p.group_base {
            Some((param, dword)) if x > crate::indirect::PART => {
                // More than the host runs in one dimension: in parts.
                // SAFETY: an open list with everything set; the parameter
                // and dword are the pipeline's.
                unsafe {
                    let mut base = 0;
                    while base < x {
                        list.list.SetComputeRoot32BitConstant(param, base, dword);
                        list.list.Dispatch((x - base).min(crate::indirect::PART), y, z);
                        base += crate::indirect::PART;
                    }
                    list.list.SetComputeRoot32BitConstant(param, 0, dword);
                }
                self.sent.forget(true, param);
            }
            // SAFETY: an open list with everything set.
            _ => unsafe { list.list.Dispatch(x, y, z) },
        }
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, true, None);
        inc_dispatched();
    }

    /// With the pass recorder on (`crate::passrec`), before an execution of
    /// the bound pipeline (`what`: the command as recorded): what it reads
    /// is recorded, and what [`crate::passrec::after`] copies of what it
    /// writes.
    #[cfg(feature = "diagnostics")]
    fn record_before(&self, list: &HostList, compute: bool, what: impl FnOnce() -> String) -> Option<crate::passrec::Token> {
        if !crate::passrec::on() {
            return None;
        }
        let p = crate::pipeline::peek_host_pipeline(self.pipeline as This)?;
        let (targets, depth): (&[usize], _) =
            if compute { (&[], None) } else { (&self.targets, Some((self.depth, self.depth_state != DEPTH_READ))) };
        crate::passrec::before(list, p, what, || self.record_views(p, compute), targets, depth)
    }

    /// The views the tables of `p`'s stages name, as the title's records
    /// have them now: each table's entries the stage names and those it
    /// picks by a root constant (a range of several views is named by its
    /// first; a view the program reaches by a heap index it computes is not
    /// here).
    #[cfg(feature = "diagnostics")]
    fn record_views(&self, p: &HostPipeline, compute: bool) -> Vec<crate::passrec::Named> {
        let roots = self.roots_ref(compute);
        let mut out = Vec::new();
        for stage in &p.stages {
            for table_plan in &stage.plan.tables {
                let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                    continue;
                };
                let mut entries: Vec<u32> = table_plan
                    .named
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.is_some())
                    .map(|(k, _)| k as u32)
                    .collect();
                for index in &table_plan.indexed {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    entries.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
                }
                entries.sort_unstable();
                entries.dedup();
                for k in entries.into_iter().filter(|&k| k < LIST_MOST) {
                    if let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) {
                        out.push(crate::passrec::Named { stage: stage.shader.stage, slot: table_plan.slot, entry: k, view });
                    }
                }
            }
        }
        out
    }

    /// Before a draw in a frame whose targets are dumped: the grid of
    /// pixels of its first target (`capture::probe_cells`), read now or as
    /// the draw before it on this list left it. With the draw's line in the
    /// frame's operations, for [`State::cells_after`].
    #[cfg(feature = "diagnostics")]
    fn cells_before(&self, list: &HostList) -> Option<(u64, usize, u64)> {
        let target = *self.targets.first()?;
        let texture = crate::resource::host_made(target as This)?;
        let (on, of, slot) = CELLS_READ.with(std::cell::Cell::get);
        let before = if on == std::ptr::from_ref(list) as usize && of == target {
            slot
        } else {
            crate::capture::probe_cells(&list.list, texture)?
        };
        Some((crate::capture::last_op(), target, before))
    }

    /// After the draw [`State::cells_before`] was called for: reads the
    /// grid again and notes the two for the frame's `frame-<n>-cells.txt`.
    #[cfg(feature = "diagnostics")]
    fn cells_after(&self, list: &HostList, before: Option<(u64, usize, u64)>) {
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        let Some((op, target, before)) = before else { return };
        let Some(texture) = crate::resource::host_made(target as This) else { return };
        let Some(after) = crate::capture::probe_cells(&list.list, texture) else { return };
        crate::capture::cells_of_draw(op, target, before, after);
        CELLS_READ.with(|c| c.set((std::ptr::from_ref(list) as usize, target, after)));
    }

    /// With `LARP_DUMP_DRAW_BYTES`, in a frame whose targets are dumped,
    /// after the draw's line in the frame's operations and before the draw:
    /// for each stage whose hash the switch names, the views its program
    /// reads, with where the host holds each one's bytes, to
    /// `capture::draw_bytes` (`frame-<n>-bytes.txt`).
    ///
    /// `arguments`: an indirect execution's record, read with the first
    /// named stage. Of a dispatch only that is read.
    #[cfg(feature = "diagnostics")]
    fn draw_bytes(&self, list: &HostList, arguments: Option<crate::capture::ByteView>) {
        let Some(wanted) = crate::capture::bytes_wanted() else { return };
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else { return };
        let mut arguments = arguments;
        // (The draw's line: the dump's own wait adds one.)
        let op = crate::capture::last_op();
        for stage in &p.stages {
            let hash = stage.shader.hash.to_ascii_lowercase();
            let mut entries = wanted.iter().filter(|w| hash.starts_with(w.hash.as_str())).peekable();
            if entries.peek().is_none() {
                continue;
            }
            let follows: Vec<&crate::capture::Follow> = entries.flat_map(|w| &w.follows).collect();
            let (notes, mut views) = if p.compute {
                (vec!["a dispatch: only its arguments are read".to_owned()], Vec::new())
            } else {
                self.bytes_of(stage, &follows)
            };
            if let Some(arguments) = arguments.take() {
                views.insert(0, arguments);
            }
            crate::capture::draw_bytes(list, op, stage.shader.hash.clone(), notes, views);
        }
    }

    /// [`State::draw_bytes`] for one stage of a draw: lines for what is not
    /// read, and the views to read (each with its name in the op record,
    /// its title address, and the host buffer and offset holding its bytes
    /// as the bind found them, or why none is read). Then, per follow, the
    /// source's word and the target's bytes at the offset it gives, or the
    /// bytes of the view its heap pick names.
    #[cfg(feature = "diagnostics")]
    fn bytes_of(
        &self,
        stage: &crate::pipeline::host::Stage,
        follows: &[&crate::capture::Follow],
    ) -> (Vec<String>, Vec<crate::capture::ByteView>) {
        use crate::capture::ByteView;
        // The host buffer, the offset in it, what it is, and the bytes of
        // it from there that hold the view's memory; or why none is read.
        type Host = Result<(ID3D12Resource, u64, String, u64), String>;
        let t = stage.translated();
        let mut notes = Vec::new();
        if t.host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
            notes.push("reads title memory by address too: those reads are not listed".to_owned());
        }
        if t.host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES) {
            notes.push("picks buffers from the view heap by index too: only those user data names are listed".to_owned());
        }
        // A host copy at a title address: its buffer and the address's
        // offset there.
        let copy_at = |s: &crate::shadow::Shadow, address: u64| -> (ID3D12Resource, u64, String, u64) {
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let what = format!("copy {} {}", s.id(), s.placement());
            (s.buffer.clone(), s.gpu(address) - base, what, s.left(address))
        };
        // A buffer view's host bytes: the copy the slot's making finds.
        let buffer_view = |view: &View| -> Option<(u64, u64, Host)> {
            let (address, len) = crate::descriptor::host::buffer_range(view)?;
            let host = match crate::descriptor::host::buffer_copy(view) {
                Some((s, a, _)) => Ok(copy_at(&s, a)),
                None if len == 0 => Err("an empty view".to_owned()),
                None => Err("no host copy".to_owned()),
            };
            Some((address, len, host))
        };
        // (name, title address, view bytes if known, host)
        let mut base: Vec<(String, u64, Option<u64>, Host)> = Vec::new();
        for (views, what) in [(&stage.root_cbvs, "cbv"), (&stage.root_srvs, "srv"), (&stage.root_uavs, "uav")] {
            for &(slot, _) in views {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                let name = format!("root{slot} {what}");
                let Some(&Root::View(address, size)) = self.roots_ref(false).get(usize::from(slot)) else {
                    notes.push(format!("{name}: not set"));
                    continue;
                };
                if crate::shadow::in_null_page(address) {
                    notes.push(format!("{name} {address:#x}: a null address (a buffer of zeros)"));
                    continue;
                }
                let block = self
                    .upload_blocks
                    .iter()
                    .find(|b| b.start <= address && address - b.start < b.len);
                let host: Host = match block {
                    // A view inside a block the list handed out: the
                    // block's bytes in the list's upload memory.
                    Some(UploadBlock { start, len, copy: Some((buffer, offset, gpu)) })
                        if what != "uav" && (what == "srv" || (gpu + address - start) % 256 == 0) =>
                    {
                        let into = address - start;
                        Ok((buffer.clone(), offset + into, "list upload block".to_owned(), len - into))
                    }
                    Some(UploadBlock { copy: None, .. }) if what != "uav" => {
                        Err("in a list upload block not yet copied".to_owned())
                    }
                    _ => match crate::shadow::find(address, 1) {
                        None => Err("no host copy".to_owned()),
                        // A root constant view not on 256 bytes of a copy
                        // the GPU does not own: filled in scratch (`root_view`).
                        Some(s) if what == "cbv" && s.gpu(address) % 256 != 0 && !s.owned() => Err(
                            "constants not on 256 bytes of their copy: filled from title memory into list scratch at \
                             submission"
                                .to_owned(),
                        ),
                        Some(s) => Ok(copy_at(&s, address)),
                    },
                };
                base.push((name, address, (size != 0).then_some(size), host));
            }
        }
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let kind = format!("{:?}", u.kind).to_ascii_lowercase();
            let name = format!("s{}+{} {kind}", u.slot, u.table_offset_dwords);
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                notes.push(format!("{name}: table not set"));
                continue;
            };
            match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                None => notes.push(format!("{name}: no view in the title's slot")),
                Some(View::Constant(address, size)) => {
                    let len = u64::from(size);
                    let on_card = crate::shadow::find(address, len).filter(|s| {
                        let (a, end) = (address as usize, (address + len) as usize);
                        (crate::host::late()
                            && crate::host::flights_write(a, end)
                            && !s.writes_stay()
                            && crate::host::flights_write_only(s, a, end))
                            || ((crate::regions::owned(a, size as usize) || crate::pieces::holds(address, len))
                                && s.owned())
                    });
                    let host = match on_card {
                        // Copied on the card from its host copy, on the list.
                        Some(s) => Ok(copy_at(&s, address)),
                        None => Err("constants: filled from title memory into list scratch at submission".to_owned()),
                    };
                    base.push((name, address, Some(len), host));
                }
                Some(view) => {
                    if let Some((address, len, host)) = buffer_view(&view) {
                        base.push((name, address, Some(len), host));
                    }
                }
            }
        }
        // User data that names a slot of the view heap holding a buffer
        // view (as the op record reads them).
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        for u in &t.host.user_data {
            if let RootType::Other(_) = u.root {
                continue;
            }
            let v = self.user_value(false, u.slot, u.root, u.dword);
            let index = if u.root == RootType::Table { v / 32 } else { v };
            let Some(view) = heap.and_then(|h| h.handle(index)).and_then(crate::descriptor::view) else {
                continue;
            };
            if let Some((address, len, host)) = buffer_view(&view) {
                base.push((format!("u{} heap slot {index}", u.index), address, Some(len), host));
            }
        }
        // The host side of the bytes `by` past a view's first.
        let shift = |host: &Host, by: u64| -> Host {
            match host.clone()? {
                (_, _, what, left) if by >= left => Err(format!("{what}: {by:#x} is past the bytes it holds ({left:#x})")),
                (buffer, offset, what, left) => Ok((buffer, offset + by, what, left - by)),
            }
        };
        let mut views: Vec<ByteView> = base
            .iter()
            .map(|(name, address, len, host)| ByteView {
                label: name.clone(),
                address: *address,
                // A view of unknown length: its first 128 bytes.
                len: len.unwrap_or(128).min(crate::capture::BYTES_SLOT),
                note: len.map(|l| format!("view {l:#x}")).unwrap_or_default(),
                host: host.clone(),
            })
            .collect();
        let named = |n: &str| base.iter().find(|b| b.0.split(' ').next() == Some(n));
        // `len` bytes of a view from byte `by`, in pieces of what one read
        // holds.
        let pieces = |views: &mut Vec<ByteView>, label: &str, note: String, address: u64, host: &Host, by: u64, len: u64| {
            const PIECE: u64 = 128;
            for at in (0..len).step_by(PIECE as usize) {
                views.push(ByteView {
                    label: if at == 0 { label.to_owned() } else { format!("{label} +{at:#x}") },
                    address: address.wrapping_add(by + at),
                    len: (len - at).min(PIECE),
                    note: if at == 0 { note.clone() } else { String::new() },
                    host: shift(host, by + at),
                });
            }
        };
        for f in follows {
            if let Some(pick) = &f.pick {
                let spec = format!("heap@{}", f.source);
                let Some(u) = t
                    .host
                    .user_data
                    .iter()
                    .find(|u| u.index == pick.user && !matches!(u.root, RootType::Other(_)))
                else {
                    notes.push(format!("{spec}: the program has no such user data"));
                    continue;
                };
                let v = u64::from(self.user_value(false, u.slot, u.root, u.dword));
                let slot = v & pick.slot_mask;
                let picked = heap
                    .and_then(|h| h.handle(slot as u32))
                    .and_then(crate::descriptor::view)
                    .and_then(|view| buffer_view(&view));
                let Some((address, len, host)) = picked else {
                    notes.push(format!("{spec}: value {v:#x}, heap slot {slot} holds no buffer view"));
                    continue;
                };
                let by = ((v >> pick.shift) & pick.element_mask).wrapping_mul(f.scale);
                let note = format!(
                    "value {v:#x}: heap slot {slot}, view {address:#x} of {len:#x} bytes, from byte {by:#x}{}",
                    if by >= len { ", past its end" } else { "" }
                );
                pieces(&mut views, &spec, note, address, &host, by, f.len);
                continue;
            }
            let mut spec = format!("{}@{}.{}", f.target, f.source, f.word);
            if f.shift != 0 {
                spec.push_str(&format!(">>{}", f.shift));
            }
            if f.mask != u64::from(u32::MAX) {
                spec.push_str(&format!("&{}", f.mask));
            }
            spec.push_str(&format!("*{}", f.scale));
            if f.count != 1 {
                spec.push_str(&format!("^{}/{}", f.count, f.stride));
            }
            let Some(source) = named(&f.source) else {
                notes.push(format!("{spec}: the program reads no such view"));
                continue;
            };
            // `None`: the heap slot the value names (`slot@`).
            let target = if f.target == "slot" {
                None
            } else {
                let Some(target) = named(&f.target) else {
                    notes.push(format!("{spec}: the program reads no such view"));
                    continue;
                };
                Some(target)
            };
            // Per heap slot named, the elements that name it.
            let mut slots: std::collections::BTreeMap<u64, Vec<u64>> = std::collections::BTreeMap::new();
            let (mut spent, mut unreadable) = (0u64, 0u64);
            for e in 0..f.count {
                let at = e * f.stride + f.word * 4;
                let past = source.2.is_some_and(|l| at + 4 > l);
                if past && f.count > 1 {
                    notes.push(format!("{spec}: element {e} on is past the source view's end"));
                    break;
                }
                if f.count == 1 && target.is_some() {
                    views.push(ByteView {
                        label: format!("{} word {}", f.source, f.word),
                        address: source.1 + at,
                        len: 4,
                        note: if past { "past the view's end".to_owned() } else { String::new() },
                        host: shift(&source.3, at),
                    });
                }
                let mut word = [0u8; 4];
                if !crate::host::read_title((source.1 + at) as *const u8, &mut word) {
                    unreadable += 1;
                    continue;
                }
                let word = u64::from(u32::from_le_bytes(word));
                let by = ((word >> f.shift) & f.mask).wrapping_mul(f.scale);
                let Some(target) = target else {
                    slots.entry(by).or_default().push(e);
                    continue;
                };
                if spent + f.len > crate::capture::FOLLOW_MOST {
                    notes.push(format!("{spec}: elements from {e} on not read (more than the bytes one follow reads)"));
                    break;
                }
                spent += f.len;
                let note = format!(
                    "word {word:#x} -> {by:#x} into the view{}",
                    if target.2.is_some_and(|l| by >= l) { ", past its end" } else { "" }
                );
                let label = if f.count == 1 {
                    format!("{}@{}.{}", f.target, f.source, f.word)
                } else {
                    format!("{}@{}.{}[{e}]", f.target, f.source, f.word)
                };
                pieces(&mut views, &label, note, target.1, &target.3, by, f.len);
            }
            if unreadable > 0 {
                notes.push(format!("{spec}: the source's word is unreadable in {unreadable} element(s)"));
            }
            let view_heap = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .map(|&h| crate::descriptor::heap(h as This))
                .find(|h| !h.samplers());
            for (index, elements) in &slots {
                let mut named_by: Vec<String> = elements.iter().take(8).map(u64::to_string).collect();
                if elements.len() > 8 {
                    named_by.push(format!("and {} more", elements.len() - 8));
                }
                let what = match (u32::try_from(*index), view_heap) {
                    (Err(_), _) => "past any heap".to_owned(),
                    (_, None) => "no view heap set".to_owned(),
                    (Ok(index), Some(h)) => match h.host() {
                        Some(host) => host.describe_pick(index, h.handle(index)),
                        None => "the view heap has no host heap".to_owned(),
                    },
                };
                notes.push(format!(
                    "{spec}: heap slot {index} (named by {} element(s): {}): {what}",
                    elements.len(),
                    named_by.join(" ")
                ));
            }
        }
        (notes, views)
    }

    /// What a draw or dispatch runs, for the device-removed report of a
    /// build without diagnostics (`HostList::note_program`): its kind and
    /// the pipeline, whose name is its programs'.
    #[cfg(not(feature = "diagnostics"))]
    fn program_text(&self, kind: &str) -> String {
        match crate::pipeline::peek_host_pipeline(self.pipeline as This) {
            Some(p) => format!("{kind} {}", p.name),
            None => kind.to_owned(),
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        let _ = write!(text, " {{mem {}}}", self.placements(&kind, compute).join(","));
        // The timing run's slowest programs: everything they bind, said in
        // the report (`crate::copystat::where_wanted`).
        if crate::host::timing_run()
            && let Some(key) = crate::copystat::where_wanted(&text)
        {
            crate::copystat::where_note(key, self.where_text(&kind, compute));
        }
        text
    }

    /// `LARP_WATCH_PICKS` (`crate::pickwatch`): for a stage of `p` that
    /// is the watched program, the slots it picks by the indices in its
    /// table, each with what the host heap holds there now, and the four
    /// floats of its constants.
    #[cfg(feature = "diagnostics")]
    fn watch_picks(&self, p: &HostPipeline, compute: bool) {
        use crate::pickwatch;
        let Some(w) = pickwatch::wanted() else { return };
        if self.heaps[0] == 0 {
            return;
        }
        let heap = crate::descriptor::heap(self.heaps[0] as This);
        let Some(host) = heap.host() else { return };
        // The view the listing names `s<slot>+<dword>`.
        let named = |(slot, dword): pickwatch::Named| match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        for stage in &p.stages {
            let program = stage.shader.hash.to_string();
            if !program.starts_with(&w.hash) {
                continue;
            }
            let t = stage.translated();
            let Some(u) = t.host.user_data.iter().find(|u| u.index == w.user) else { continue };
            let offset = match u.root {
                RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                _ => self.user_value(compute, u.slot, u.root, u.dword),
            };
            let Some(View::Placed(_, _, desc)) = named(w.heap_view) else { continue };
            let table = (u64::from(desc[10]) | u64::from(desc[11]) << 32) + u64::from(offset);
            for &at in &w.offsets {
                let Some(slot) = pickwatch::peek::<u32>(table + u64::from(at)) else { continue };
                let handle = heap.handle(slot);
                if pickwatch::pick_changed(table, at, slot, host.pick_key(slot, handle)) {
                    pickwatch::say_pick(&program, table, at, slot, &host.describe_pick(slot, handle));
                }
            }
            // The floats' view: constants, or a buffer view (the glass reads
            // them from the first record of a buffer view of its draw).
            let floats_at = w.constants.and_then(|(view, byte)| {
                let address = match named(view)? {
                    View::Constant(address, _) => address,
                    view => crate::descriptor::host::buffer_range(&view)?.0,
                };
                Some(address + u64::from(byte))
            });
            if let Some(at) = floats_at
                && let Some(values) = pickwatch::peek::<[f32; 4]>(at)
            {
                pickwatch::floats(&program, table, values);
            }
        }
    }

    /// The heap of the element stride table of the bound view heap
    /// ([`larp_shader::emit::SLOT_STRIDES`]; diagnostics).
    #[cfg(feature = "diagnostics")]
    fn strides_heap(&self) -> Option<String> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        Some(crate::host::heap_kind(heap.host()?.strides_buffer()?))
    }

    /// Everything a command binds, for the timing run's report on the
    /// slowest programs (diagnostics): the command (group counts of a
    /// dispatch; an indirect one's arguments are the card's, written
    /// before it runs, and are not read here), then per stage its root
    /// views and the views its tables name, each with the title range, the
    /// host copy's range and placement ([`crate::shadow::Shadow::placement`])
    /// and the heap its buffer was made in, whether the program may write
    /// it, textures with their size and heap; our directory of title memory
    /// by address with what it numbers, our fault notes and stride table;
    /// a draw's vertex and index buffers.
    #[cfg(feature = "diagnostics")]
    fn where_text(&self, kind: &str, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return format!("{kind}: no host pipeline");
        };
        let copy = |s: &crate::shadow::Shadow| {
            let (start, len) = s.span();
            format!(
                "copy {start:#x}+{len:#x} {} {}{}",
                s.placement(),
                crate::host::heap_kind(&s.buffer),
                if s.writes_pending() { " (shader writes pending)" } else { "" }
            )
        };
        let texture = |r: This| {
            crate::resource::host_made(r).map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!(
                    "texture dim {} {}x{}x{} mips {} f{} {}",
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::heap_kind(t)
                )
            })
        };
        let mut text = format!("{kind} {}", p.name);
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}: stores {} stores-by-address {}", stage.shader.hash, t.stores, t.stores_by_address);
            if t.host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
                let _ = write!(text, "; reads title memory by address: {}", crate::memory::where_text());
            }
            if t.host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES) {
                let _ = write!(
                    text,
                    "; picks buffers from the view heap by index (any buffer view of the heap; not listed), stride table {}",
                    self.strides_heap().unwrap_or_else(|| "none".into())
                );
            }
            for (views, what) in [(&stage.root_cbvs, "cbv"), (&stage.root_srvs, "srv"), (&stage.root_uavs, "uav (written)")] {
                for &(slot, _) in views {
                    if slot >= larp_shader::emit::sites::SLOT_RTAS {
                        continue;
                    }
                    match self.roots_ref(compute).get(usize::from(slot)) {
                        Some(&Root::View(address, size)) => {
                            let host = crate::shadow::find(address, 1).map(|s| copy(&s)).unwrap_or_else(|| "no copy".into());
                            let _ = write!(text, "; root {slot} {what} {address:#x} size {size:#x}: {host}");
                        }
                        _ => {
                            let _ = write!(text, "; root {slot} {what} not set");
                        }
                    }
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    let _ = write!(text, "; table {}+{} {:?} not set", u.slot, u.table_offset_dwords, u.kind);
                    continue;
                };
                let view = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4);
                let what = match &view {
                    None => "no view".to_owned(),
                    Some(View::Constant(address, size)) => format!("constants {address:#x} size {size:#x} (scratch: up)"),
                    Some(v) => match crate::descriptor::host::buffer_copy(v) {
                        Some((s, address, len)) => format!("buffer {address:#x} size {len:#x}: {}", copy(&s)),
                        None => match v {
                            View::Shader(r, _) | View::Unordered(r, ..) => {
                                texture(*r as This).unwrap_or_else(|| describe(Some(v)))
                            }
                            _ => describe(Some(v)),
                        },
                    },
                };
                let written = matches!(view, Some(View::Unordered(..)) | Some(View::Placed(true, ..)));
                let _ = write!(
                    text,
                    "; table {}+{} {:?}{}: {what}",
                    u.slot,
                    u.table_offset_dwords,
                    u.kind,
                    if written { " (written)" } else { "" }
                );
            }
        }
        if !compute {
            for (slot, v) in self.vertex.iter().enumerate() {
                if p.slots & 1 << slot != 0 && v.address != 0 {
                    let host = crate::shadow::find(v.address, u64::from(v.size.max(1)))
                        .map(|s| copy(&s))
                        .unwrap_or_else(|| "no copy".into());
                    let _ = write!(text, "; vertex {slot} {:#x} size {:#x}: {host}", v.address, v.size);
                }
            }
            if kind.starts_with("indexed") {
                let host = crate::shadow::find(self.index.address, u64::from(self.index.size.max(1)))
                    .map(|s| copy(&s))
                    .unwrap_or_else(|| "no copy".into());
                let _ = write!(text, "; index {:#x} size {:#x}: {host}", self.index.address, self.index.size);
            }
            for &t in &self.targets {
                if let Some(d) = texture(t as This) {
                    let _ = write!(text, "; target {d}");
                }
            }
            if let Some(d) = texture(self.depth as This) {
                let _ = write!(text, "; depth {d}");
            }
        }
        text
    }

    /// Where the buffer memory a command reads lives (diagnostics, for the
    /// timing run's sums by placement, `crate::copystat`): for its root
    /// views, vertex and index buffers and the buffer views of its tables,
    /// each host copy's [`crate::shadow::Shadow::placement`], and "up" for
    /// constant buffer views of tables (filled in scratch memory, or on the
    /// card behind flights). Views picked by index from the heap are not
    /// looked at.
    #[cfg(feature = "diagnostics")]
    fn placements(&self, kind: &str, compute: bool) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        let mut add = |what: &'static str| {
            if !out.contains(&what) {
                out.push(what);
            }
        };
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return Vec::new();
        };
        for stage in &p.stages {
            // Our own buffers of a program that reads title memory by
            // address or picks buffers from the heap by index.
            let host = &stage.translated().host;
            if host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
                match crate::memory::directory_in_pc() {
                    Some(true) => add("dir-pc"),
                    Some(false) => add("dir-card"),
                    None => {}
                }
            }
            if host.root_uavs.contains(&larp_shader::emit::SLOT_FAULTS) {
                add("faults-pc");
            }
            if host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES)
                && self.strides_heap().is_some_and(|h| h.contains("PC memory"))
            {
                add("strides-pc");
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot))
                    && let Some(s) = crate::shadow::find(*address, 1)
                {
                    add(s.placement());
                }
            }
            for u in stage.translated().used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    continue;
                };
                match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                    Some(View::Constant(..)) => add("up"),
                    Some(view) => {
                        if let Some((s, _, _)) = crate::descriptor::host::buffer_copy(&view) {
                            add(s.placement());
                        }
                    }
                    None => {}
                }
            }
        }
        if !compute {
            for (slot, v) in self.vertex.iter().enumerate() {
                if p.slots & 1 << slot != 0
                    && v.address != 0
                    && let Some(s) = crate::shadow::find(v.address, u64::from(v.size.max(1)))
                {
                    add(s.placement());
                }
            }
            if kind.starts_with("indexed")
                && let Some(s) = crate::shadow::find(self.index.address, u64::from(self.index.size.max(1)))
            {
                add(s.placement());
            }
        }
        out
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.rect_indirect_cache = None;
        if self.masked_out() {
            return;
        }
        // More than 65,535 groups in a dimension is undefined on the host
        // (D3D12's limit); cut to that, said once.
        let x = if x > 65_535 {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(groups = x, "a mesh dispatch over 65,535 groups is cut to 65,535"));
            65_535
        } else {
            x
        };
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = self.prepare_for(list, true).is_some();
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("mesh {x}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("mesh"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || format!("mesh {x}"));
            list.note_gpu_work();
            list.bump_indirect_epoch();
            // SAFETY: an open list with everything set. List7 inherits DispatchMesh.
            unsafe { list.list7.DispatchMesh(x, 1, 1) };
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            inc_drawn();
        }
        self.queried(list, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn probe_view_words(
        &self,
        compute: bool,
        slot: u8,
        table_offset_dwords: u32,
        byte_offset: u64,
        count: usize,
    ) -> Vec<u32> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return Vec::new();
        };
        let Some(view) = crate::descriptor::view(table + u64::from(table_offset_dwords) * 4) else {
            return Vec::new();
        };
        let want = (count * 4) as u64;
        let addr = match view {
            View::Constant(addr, size) => {
                if byte_offset + want > u64::from(size) {
                    return Vec::new();
                }
                addr
            }
            View::Placed(_, resource, desc) => {
                const BUFFER: u32 = 1;
                let size = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
                if resource[0] != BUFFER || byte_offset + want > size {
                    return Vec::new();
                }
                u64::from(desc[10]) | (u64::from(desc[11]) << 32)
            }
            _ => match crate::descriptor::host::buffer_range(&view) {
                Some((addr, size)) if byte_offset + want <= size => addr,
                _ => return Vec::new(),
            },
        };
        let mut bytes = vec![0u8; count * 4];
        if !addr.checked_add(byte_offset).is_some_and(|at| crate::host::read_into(at as *const u8, &mut bytes)) {
            return Vec::new();
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn resolve_table_resource(
        &self,
        compute: bool,
        slot: u8,
        offset_dwords: u32,
    ) -> Option<usize> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let view = crate::descriptor::view(table + u64::from(offset_dwords) * 4)?;
        let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
        match view {
            View::Shader(r, _) | View::Unordered(r, ..) => Some(r),
            _ => None,
        }
    }

    fn observe_rr_dispatch(&self, p: &HostPipeline) {
        if !crate::rr::ready() {
            return;
        }
        if p.stages.iter().any(|s| s.shader.hash == "71883e40620a567a") {
            let words = self.probe_view_words(true, 1, 152, 0, 120);
            if !words.is_empty() {
                crate::rr::note_view(&words);
            }
        }
        if p.stages.iter().any(|s| s.shader.hash == "63381c3250b287fa")
            && let Some(resource) = self.resolve_table_resource(true, 1, 56)
        {
            crate::rr::note_hit_distance(resource);
        }
    }
    /// The host slot of the title's slot that the table entry `u` names,
    /// made from the title's record, and the memory of its view made
    /// readable for the draw.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        if let Some(view) = host.mirror(index, handle, true) {
            // Why the slot reads nothing: as made now, or as made before.
            #[cfg(feature = "diagnostics")]
            {
                let now = crate::nullviews::last();
                let why = if now != 0 { now } else { host.null_why(index) };
                crate::nullviews::note(why, u.slot, u.table_offset_dwords, &view);
            }
            // Sampler-only path, no buffer upload to resolve.
            let _ = readable(list, u.kind, &view, None);
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::is_texture_view(&view) {
                crate::texlevels::bind(std::ptr::from_ref(list) as usize, handle);
            }
        }
    }

    /// Whether the table entry `u` names lies at or past the host heap's
    /// count: the title's slot there has no host slot of its own.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    fn past_host(&self, u: &UsedResource, compute: bool) -> bool {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return false;
        };
        let end = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(table) else {
            return false;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
            return false;
        };
        index >= host.count()
    }

    /// For a stage that reads no table through lists: the host slots of
    /// the entries `used` names in sampler tables, made from the title's
    /// records. (The translator reads every view descriptor of a table
    /// through the stage's lists; such a stage reads samplers alone through
    /// its tables.)
    fn mirror_sampler_used(&self, list: &HostList, used: &[UsedResource], compute: bool) {
        #[cfg(not(feature = "diagnostics"))]
        {
            let mut cached: Option<(usize, &crate::descriptor::Heap, &crate::descriptor::host::HostHeap)> = None;
            let roots = self.roots_ref(compute);
            for u in used {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                let (heap, host) = match cached {
                    Some((k, h, hh)) if k == self.heaps[1] && h.index(handle).is_some() => (h, hh),
                    _ => {
                        let Some(h) = self.heap_of(handle) else { continue };
                        let Some(hh) = h.host() else { continue };
                        if self.heaps[1] != 0 && std::ptr::from_ref(h) as usize == self.heaps[1] {
                            cached = Some((self.heaps[1], h, hh));
                        }
                        (h, hh)
                    }
                };
                let Some(index) = heap.index(handle) else { continue };
                if index < host.count() {
                    host.mirror_sampler_fast(index, handle);
                }
            }
            let _ = list;
            return;
        }
        #[cfg(feature = "diagnostics")]
        for u in used {
            if !self.past_host(u, compute) {
                self.table_entry(list, u, compute);
            }
        }
    }

    fn sampler_tables(&self, list: &HostList, used: &[UsedResource], compute: bool) {
        #[cfg(feature = "diagnostics")]
        let _whole = {
            use crate::descriptor::host::drawstat;
            drawstat::span(drawstat::TABLES, drawstat::TABLES_T)
        };
        #[cfg(not(feature = "diagnostics"))]
        {
            let mut cached: Option<(usize, &crate::descriptor::Heap, &crate::descriptor::host::HostHeap)> = None;
            let roots = self.roots_ref(compute);
            for u in used {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                let (heap, host) = match cached {
                    Some((k, h, hh)) if k == self.heaps[1] && h.index(handle).is_some() => (h, hh),
                    _ => {
                        let Some(h) = self.heap_of(table) else { continue };
                        if !h.samplers() {
                            continue;
                        }
                        let Some(hh) = h.host() else { continue };
                        if self.heaps[1] != 0 && std::ptr::from_ref(h) as usize == self.heaps[1] {
                            cached = Some((self.heaps[1], h, hh));
                        }
                        (h, hh)
                    }
                };
                if !heap.samplers() {
                    continue;
                }
                let Some(index) = heap.index(handle) else { continue };
                if index < host.count() {
                    host.mirror_sampler_fast(index, handle);
                }
            }
            let _ = list;
            return;
        }
        // (The plan's entries read through tables.)
        #[cfg(feature = "diagnostics")]
        for u in used {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            if self.heap_of(table).is_some_and(|h| h.samplers()) && !self.past_host(u, compute) {
                self.table_entry(list, u, compute);
            }
        }
    }

    fn prepare_srv_cache(&mut self, refresh: (u64, u64), indirect_epoch: u64, seq: u64) {
        let key = (refresh.0, refresh.1, seq, self.seen.objects_emptied);
        if self.srv_cache_key != key {
            self.srv_cache_key = key;
            self.srv_gpu_cache.clear();
            self.fed_srv_pad_cache.clear();
        }
        let pad_key = (key.0, key.1, indirect_epoch, key.2, key.3);
        if self.srv_pad_gpu_key != pad_key {
            self.srv_pad_gpu_key = pad_key;
            self.srv_pad_gpu_cache.clear();
            self.fed_pad_gpu_cache.clear();
        }
    }

    fn prepare_table_srv_cache(&mut self, refresh: (u64, u64), seq: u64, moved: u64) {
        let key = (refresh.0, refresh.1, seq, self.seen.objects_emptied, moved);
        let published = crate::descriptor::stage::published();
        let changed = self.table_srv_cache_key != key;
        if changed || self.placeholder_epoch != published {
            // Earlier draws and bundles still name the old slots. Only drop
            // the lookup entries, leaving the allocations and holds intact.
            self.placeholder_slots.clear();
            self.placeholder_epoch = published;
        }
        if changed {
            self.table_srv_cache_key = key;
            self.table_srv_slot_cache.clear();
            self.fed_table_srv_cache.clear();
        }
    }

    /// Snapshots every promoted descriptor entry used by `stage` one
    /// persistent table at a time under `crate::list::table_reading(i)`,
    /// matching `State::stand`'s lock discipline (never holding two table
    /// locks at once, and never running staging/driver calls under the lock).
    fn snapshot_promoted_tables(
        &mut self,
        heap: Option<&crate::descriptor::Heap>,
        compute: bool,
        stage: &crate::pipeline::host::Stage,
    ) {
        self.promoted_records.clear();
        if stage.promoted_srvs.is_empty()
            && stage.promoted_table_srvs.is_empty()
            && stage.promoted_bundle.is_none()
            && stage.promoted_table_uavs.is_empty()
            && stage.promoted_uav_bundle.is_none()
            && stage.promoted_cbvs.is_empty()
        {
            return;
        }
        let mut slot_mask = 0u64;
        let mut mark = |ts: u8| {
            if ts < 64 {
                slot_mask |= 1u64 << ts;
            }
        };
        for &(_, ts, ..) in &stage.promoted_srvs {
            mark(ts);
        }
        for &(_, ts, ..) in &stage.promoted_table_srvs {
            mark(ts);
        }
        if let Some(b) = &stage.promoted_bundle {
            for &(_, _, ts, ..) in &b.entries {
                mark(ts);
            }
        }
        for &(_, ts, ..) in &stage.promoted_table_uavs {
            mark(ts);
        }
        if let Some(b) = &stage.promoted_uav_bundle {
            for &(_, _, ts, ..) in &b.entries {
                mark(ts);
            }
        }
        for &(ts, ..) in &stage.promoted_cbvs {
            mark(ts);
        }
        while slot_mask != 0 {
            let table_slot = slot_mask.trailing_zeros() as u8;
            slot_mask &= slot_mask - 1;
            self.snapshot_promoted_slot(heap, compute, table_slot, |capture| {
                for &(_, ts, entry, ..) in &stage.promoted_srvs {
                    if ts == table_slot {
                        capture(entry);
                    }
                }
                for &(_, ts, entry, ..) in &stage.promoted_table_srvs {
                    if ts == table_slot {
                        capture(entry);
                    }
                }
                if let Some(b) = &stage.promoted_bundle {
                    for &(_, _, ts, entry, _) in &b.entries {
                        if ts == table_slot {
                            capture(entry);
                        }
                    }
                }
                for &(_, ts, entry, ..) in &stage.promoted_table_uavs {
                    if ts == table_slot {
                        capture(entry);
                    }
                }
                if let Some(b) = &stage.promoted_uav_bundle {
                    for &(_, _, ts, entry, _) in &b.entries {
                        if ts == table_slot {
                            capture(entry);
                        }
                    }
                }
                for &(ts, entry, _) in &stage.promoted_cbvs {
                    if ts == table_slot {
                        capture(entry);
                    }
                }
            });
        }
    }

    /// Snapshots all requested entries of one `table_slot` under its
    /// `crate::list::table_reading(i)` lock (if persistent), then drops the lock.
    fn snapshot_promoted_slot(
        &mut self,
        heap: Option<&crate::descriptor::Heap>,
        compute: bool,
        table_slot: u8,
        entries: impl FnOnce(&mut dyn FnMut(u32)),
    ) {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(table_slot)) else {
            return;
        };
        let described = self.table_slots[usize::from(compute)]
            .get(usize::from(table_slot))
            .filter(|s| s.table == table)
            .map_or(Described::None, |s| s.described);
        let in_heap = heap
            .filter(|h| h.index(table).is_some())
            .map(|h| entries_in(h, table));
        let _guard = match described {
            Described::Persistent(i) => crate::list::table_reading(i),
            _ => None,
        };
        let records = &mut self.promoted_records;
        let mut capture = |entry: u32| {
            if in_heap.is_some_and(|n| entry >= n) {
                return;
            }
            if records.iter().any(|&(s, e, _)| s == table_slot && e == entry) {
                return;
            }
            let handle = table.wrapping_add(u64::from(entry) * 32);
            records.push((table_slot, entry, crate::descriptor::record_words(handle)));
        };
        entries(&mut capture);
    }

    /// Reads the 4-qword descriptor record for `(table_slot, entry)`, preferring
    /// the atomic per-table snapshot from [`Self::snapshot_promoted_tables`] and
    /// falling back to a single-entry locked read for direct callers/tests.
    fn promoted_record_words(&self, compute: bool, table_slot: u8, entry: u32, table: u64) -> [u64; 4] {
        if let Some(&(_, _, words)) = self.promoted_records.iter().find(|&&(s, e, _)| s == table_slot && e == entry) {
            return words;
        }
        let described = self.table_slots[usize::from(compute)]
            .get(usize::from(table_slot))
            .filter(|s| s.table == table)
            .map_or(Described::None, |s| s.described);
        let _guard = match described {
            Described::Persistent(i) => crate::list::table_reading(i),
            _ => None,
        };
        crate::descriptor::record_words(table.wrapping_add(u64::from(entry) * 32))
    }

    /// Both table CBVs and SRVs backed by constant records can reuse the
    /// same scratch copy only until a command may have written its source.
    fn prepare_cbv_cache(&mut self, refresh: (u64, u64), indirect_epoch: u64, seq: u64) {
        let key = (refresh.0, refresh.1, indirect_epoch, seq);
        if self.cbv_cache_key != key {
            self.cbv_cache_key = key;
            self.cbv_gpu_cache.clear();
            self.const_raw_srv.clear();
        }
    }

    /// Constant records can be promoted to CBVs or reinterpreted as SRVs.
    /// Only return None when a submission-time CPU fill is safe. Refresh
    /// orders a flight through a different copy before this copy's upload.
    fn promoted_constant_shadow(
        &mut self,
        list: &HostList,
        address: u64,
        len: u64,
    ) -> Lookup<&std::sync::Arc<crate::shadow::Shadow>> {
        let source = if crate::heapfeed::holds(address, len) {
            if !crate::heapfeed::touches_cards_own(address, len) {
                return Ok(None);
            }
            PromotedSource::Card
        } else if crate::pieces::holds(address, len) || crate::regions::owned(address as usize, len as usize) {
            PromotedSource::Card
        } else {
            promoted_mirror_source(list, address, len)
        };
        let shadow = source.shadow(|| self.memo.find_ref(address, len, Asker::Constants))?;
        if let Some(shadow) = shadow {
            shadow.refresh(list, address, len, Ask::sized(Who::TableCbv, len));
        }
        Ok(shadow)
    }

    /// Resolves a promoted static table CBV `(table_slot, entry)` to a
    /// guaranteed 256-byte-aligned GPU virtual address for `Set*RootConstantBufferView`.
    #[cfg(test)]
    fn promoted_cbv_gpu(&mut self, list: &HostList, compute: bool, table_slot: u8, entry: u32) -> Result<u64, UploadUnavailable> {
        let mut steady = true;
        self.promoted_cbv_gpu_tracked(list, compute, table_slot, entry, &mut steady)
    }

    fn promoted_cbv_gpu_tracked(
        &mut self,
        list: &HostList,
        compute: bool,
        table_slot: u8,
        entry: u32,
        steady_out: &mut bool,
    ) -> Result<u64, UploadUnavailable> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(table_slot)) else {
            return Ok(crate::shadow::zeros().unwrap_or(0));
        };
        let words = self.promoted_record_words(compute, table_slot, entry, table);
        let (address, size) = match crate::descriptor::record_from_words(words) {
            Some(crate::descriptor::DecodedRecord::Constant(address, size)) => (address, size),
            Some(crate::descriptor::DecodedRecord::Staged(r)) => match crate::descriptor::view_of_record(&r) {
                Some(View::Constant(address, size)) => (address, size),
                _ => return Ok(crate::shadow::zeros().unwrap_or(0)),
            },
            None => return Ok(crate::shadow::zeros().unwrap_or(0)),
        };
        if address == 0 || size == 0 {
            return Ok(crate::shadow::zeros().unwrap_or(0));
        }
        // Use the fed heap directly when aligned. Only CPU-written ranges can
        // use cached scratch when a copy is needed.
        if let Some(shadow) = crate::heapfeed::copy_holding(address, u64::from(size)) {
            hold_fed_once(&mut self.fed_held, list, shadow, address, u64::from(size), Who::TableCbv);
            let gpu = shadow.gpu(address);
            let need = u64::from(size).next_multiple_of(256);
            if gpu % 256 == 0 && shadow.room(address) >= need {
                return Ok(gpu);
            }
            if crate::heapfeed::touches_cards_own(address, u64::from(size)) {
                *steady_out = false;
                return Ok(list
                    .card_constants(shadow, address, u64::from(size))
                    .unwrap_or_else(|| crate::shadow::zeros().unwrap_or(0)));
            }
            if let Some(&cached) = self.cbv_gpu_cache.get(&(address, size)) {
                return Ok(cached);
            }
            if let Some((_, _, sg, to)) = list.scratch_view(u64::from(size)) {
                list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
                self.cbv_gpu_cache.insert((address, size), sg);
                return Ok(sg);
            }
            // A full-length promoted SRV also reaches this CBV path.
            PromotedNull::Missed.mark(steady_out);
            return Ok(crate::shadow::zeros().unwrap_or(0));
        }
        // Fast path 2: per-list cache for upload blocks, unwritten pieces, aligned
        // on-card buffers (scoped by prepare_cbv_cache),
        // and deferred CPU scratch fills.
        if let Some(&cached) = self.cbv_gpu_cache.get(&(address, size)) {
            return Ok(cached);
        }
        // Upload block handed out by this list (if 256-byte aligned).
        if !self.upload_blocks.is_empty()
            && let Some((_, gpu)) = self.upload_view(list, address)
            && gpu % 256 == 0
        {
            self.cbv_gpu_cache.insert((address, size), gpu);
            return Ok(gpu);
        }
        if let Some(shadow) = self.promoted_constant_shadow(list, address, u64::from(size))? {
            let gpu = shadow.gpu(address);
            if gpu % 256 == 0 && shadow.room(address) >= u64::from(size).next_multiple_of(256) {
                self.cbv_gpu_cache.insert((address, size), gpu);
                return Ok(gpu);
            }
            if shadow.pieces_buffer()
                && let Some(from) = crate::pieces::readable_unwritten(address, u64::from(size), crate::pieces::Reader::Constants)
                && let Some((_, _, sg, to)) = list.scratch_view(u64::from(size))
            {
                // SAFETY: `size` bytes of list scratch held until reset.
                let into = unsafe { std::slice::from_raw_parts_mut(to, size as usize) };
                if crate::host::read_title(from as *const u8, into) {
                    self.cbv_gpu_cache.insert((address, size), sg);
                    return Ok(sg);
                }
            }
            *steady_out = false;
            return list.card_constants(shadow, address, u64::from(size)).ok_or(UploadUnavailable);
        }
        if crate::regions::touches_owned(address as usize, size as usize) {
            crate::regions::refused(crate::regions::Refused::Constants, address as usize, size as usize);
        }
        if let Some((_, _, sg, to)) = list.scratch_view(u64::from(size)) {
            list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
            self.cbv_gpu_cache.insert((address, size), sg);
            return Ok(sg);
        }
        PromotedNull::Missed.mark(steady_out);
        Ok(crate::shadow::zeros().unwrap_or(0))
    }

    fn cached_srv(&self, key: (u32, u32, u32)) -> Option<(u64, u32)> {
        self.srv_gpu_cache.get(&key).or_else(|| self.srv_pad_gpu_cache.get(&key)).copied()
    }

    /// Even a piece's system copy stops representing it after a GPU write.
    /// Only direct views may use the longer-lived descriptor cache.
    fn cache_srv_snapshot(&mut self, key: (u32, u32, u32), gpu: u64) -> (u64, u32) {
        let binding = (gpu, 0);
        if gpu != 0 {
            self.srv_pad_gpu_cache.insert(key, binding);
        }
        binding
    }

    /// A failed allocation may bind the real, nonzero VA of the zero buffer.
    /// Decide whether to cache the snapshot before substituting that VA.
    fn bind_srv_snapshot(
        &mut self,
        key: (u32, u32, u32),
        gpu: Option<u64>,
        zeros: impl FnOnce(PromotedNull) -> (u64, u32),
    ) -> (u64, u32) {
        match gpu {
            Some(va) if va != 0 => self.cache_srv_snapshot(key, va),
            _ => zeros(PromotedNull::Missed),
        }
    }

    fn pad_unwritten_piece(
        &mut self,
        key: (u32, u32, u32),
        from: u64,
        copy_len: usize,
        gpu: u64,
        scratch: &mut [u8],
    ) -> Option<(u64, u32)> {
        let (bytes, padding) = scratch.split_at_mut(copy_len);
        if !crate::host::read_title(from as *const u8, bytes) {
            return None;
        }
        padding.fill(0);
        Some(self.cache_srv_snapshot(key, gpu))
    }

    /// Resolves a promoted static constant-offset read-only table buffer SRV
    /// `(table_slot, entry, max_bytes)` to a guaranteed 16-byte-aligned
    /// `(gpu_va, bias)` pair for `Set*RootShaderResourceView`, where `bias`
    /// (`0, 4, 8, or 12`) is packed into `USER_PROMOTED_SRV_SHIFTS`.
    ///
    /// Guarantees at least `need = max_bytes.max(16) <= 65536` live bytes from
    /// `gpu_va + bias` with deterministic zero-padding for any truncated view
    /// (`0 < len < need`), so an unbounded D3D12 root SRV can never page-fault
    /// or read stale tail bytes past the title's buffer bounds.
    fn promoted_srv_gpu(
        &mut self,
        list: &HostList,
        compute: bool,
        table_slot: u8,
        entry: u32,
        max_bytes: u32,
        steady_out: &mut bool,
    ) -> Result<(u64, u32), UploadUnavailable> {
        let mut zeros = |why: PromotedNull| {
            why.mark(steady_out);
            inc_promoted_srv(9);
            (crate::shadow::zeros().unwrap_or(0), 0u32)
        };
        let need = u64::from(max_bytes.max(16));
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(table_slot)) else {
            return Ok(zeros(PromotedNull::Described));
        };
        let words = self.promoted_record_words(compute, table_slot, entry, table);
        let Some(decoded) = crate::descriptor::record_from_words(words) else {
            return Ok(zeros(PromotedNull::Described));
        };
        let r = match decoded {
            crate::descriptor::DecodedRecord::Staged(r) => r,
            crate::descriptor::DecodedRecord::Constant(address, size) => {
                if address == 0 || size == 0 || !address.is_multiple_of(4) {
                    return Ok(zeros(PromotedNull::Described));
                }
                if u64::from(size) >= need {
                    self.prepare_cbv_cache(list.refresh_key(), list.indirect_epoch(), crate::descriptor::stage::seq());
                    inc_promoted_srv(7);
                    return Ok((self.promoted_cbv_gpu_tracked(list, compute, table_slot, entry, steady_out)?, 0));
                }
                if let Some(shadow) = self.promoted_constant_shadow(list, address, u64::from(size))? {
                    let gpu = list.card_srv_padded(shadow, address, u64::from(size), need).ok_or(UploadUnavailable)?;
                    *steady_out = false;
                    inc_promoted_srv(6);
                    return Ok((gpu, 0));
                }
                if let Some((_, _, sg, to)) = list.scratch_view(need) {
                    let copy_len = size as usize;
                    // SAFETY: `to` is mapped for `need` bytes on an upload heap.
                    unsafe { std::ptr::write_bytes(to.add(copy_len), 0, need as usize - copy_len) };
                    list.defer_fill(to, address as *const u8, copy_len, crate::host::StepFrom::FillTable);
                    *steady_out = false;
                    inc_promoted_srv(8);
                    return Ok((sg, 0));
                }
                return Ok(zeros(PromotedNull::Missed));
            }
        };
        // Fast path 1: fed graphics heap (`carried_bytes`, zero locks, zero staging).
        if let Some((at, len)) = crate::descriptor::stage::carried_bytes(&r) {
            if len == 0 || !at.is_multiple_of(4) {
                return Ok(zeros(PromotedNull::Described));
            }
            let view_len = u64::from(len);
            if view_len >= need
                && let Some(copy) = crate::heapfeed::copy_holding(at, need)
            {
                let offset = copy.offset(at);
                let gpu = copy.gpu(at);
                let bias = (offset & 15) as u32;
                if offset >= u64::from(bias) && gpu >= u64::from(bias) && copy.left(at) >= need {
                    hold_fed_once(&mut self.fed_held, list, copy, at, need, Who::TableSrv);
                    inc_promoted_srv(0);
                    return Ok((gpu - u64::from(bias), bias));
                }
            }
            if crate::heapfeed::holds(at, view_len) {
                let copy_len = view_len.min(need);
                let pad_key = (at, len, max_bytes);
                if !crate::heapfeed::touches_cards_own(at, copy_len) {
                    if let Some(&sg) = self.fed_srv_pad_cache.get(&pad_key) {
                        inc_promoted_srv(2);
                        return Ok((sg, 0));
                    }
                    if let Some((_, _, sg, to)) = list.scratch_view(need) {
                        let copy_len = copy_len as usize;
                        // SAFETY: scratch is mapped for `need` bytes and copy_len <= need.
                        unsafe { std::ptr::write_bytes(to.add(copy_len), 0, need as usize - copy_len) };
                        list.defer_fill(to, at as *const u8, copy_len, crate::host::StepFrom::FillTable);
                        self.fed_srv_pad_cache.insert(pad_key, sg);
                        inc_promoted_srv(1);
                        return Ok((sg, 0));
                    }
                    return Ok(zeros(PromotedNull::Missed));
                }
                if let Some(&sg) = self.fed_pad_gpu_cache.get(&pad_key) {
                    inc_promoted_srv(2);
                    return Ok((sg, 0));
                }
                if let Some(copy) = crate::heapfeed::copy_holding(at, copy_len) {
                    hold_fed_once(&mut self.fed_held, list, copy, at, copy_len, Who::TableSrv);
                    inc_promoted_srv(11);
                    let Some(va) = list.card_srv_padded(copy, at, copy_len, need).filter(|&va| va != 0) else {
                        return Ok(zeros(PromotedNull::Missed));
                    };
                    self.fed_pad_gpu_cache.insert(pad_key, va);
                    return Ok((va, 0));
                }
                return Ok(zeros(PromotedNull::Missed));
            }
        }
        // Fast path 2: per-list cache keyed by immutable descriptor `(i, generation, max_bytes)`.
        let cache_key = (r.i, r.generation, max_bytes);
        if let Some(cached) = self.cached_srv(cache_key) {
            inc_promoted_srv(2);
            return Ok(cached);
        }
        let Some(view) = crate::descriptor::view_of_record(&r) else {
            return Ok(zeros(PromotedNull::Missed));
        };
        if !self.upload_blocks.is_empty()
            && let Some((address, len)) = crate::descriptor::host::buffer_range(&view)
            && len > 0
            && address.is_multiple_of(4)
            && self.in_upload_block(address)
            && let Some((offset, gpu, block_left)) = self.upload_view_left(list, address)
        {
            let view_len = u64::from(len);
            let bias = (offset & 15) as u32;
            if view_len >= need && block_left >= need && offset >= u64::from(bias) && gpu >= u64::from(bias) {
                let ans = (gpu - u64::from(bias), bias);
                self.srv_gpu_cache.insert(cache_key, ans);
                inc_promoted_srv(3);
                return Ok(ans);
            }
            let copy_len = view_len.min(block_left).min(need) as usize;
            if copy_len > 0
                && let Some((_, _, sg, to)) = list.scratch_view(need)
            {
                // SAFETY: `to` is mapped for `need` bytes on an upload heap.
                unsafe { std::ptr::write_bytes(to.add(copy_len), 0, need as usize - copy_len) };
                list.defer_fill(to, address as *const u8, copy_len, crate::host::StepFrom::FillUpload);
                *steady_out = false;
                inc_promoted_srv(4);
                return Ok((sg, 0));
            }
            return Ok(zeros(PromotedNull::Missed));
        }
        if let Some((shadow, address, len)) = crate::descriptor::host::try_buffer_copy(&view)? {
            if len == 0 || !address.is_multiple_of(4) || crate::shadow::in_null_page(address) {
                return Ok(zeros(PromotedNull::Described));
            }
            let left = shadow.left(address);
            let refresh_len = len.min(left);
            if refresh_len == 0 {
                return Ok(zeros(PromotedNull::Missed));
            }
            let gpu = shadow.gpu(address);
            let offset = shadow.offset(address);
            let bias = (offset & 15) as u32;
            let direct_ok = len >= need && left >= need && offset >= u64::from(bias) && gpu >= u64::from(bias);
            let copy_len = refresh_len.min(need);
            if !direct_ok
                && !shadow.only_held()
                && !crate::regions::owned(address as usize, copy_len as usize)
                && !crate::pieces::holds(address, copy_len)
                && promoted_mirror_source(list, address, copy_len) == PromotedSource::Cpu
                && let Some((_, _, sg, to)) = list.scratch_view(need)
            {
                let copy_len = copy_len as usize;
                // SAFETY: `to` is mapped for `need` bytes on an upload heap.
                unsafe { std::ptr::write_bytes(to.add(copy_len), 0, need as usize - copy_len) };
                list.defer_fill(to, address as *const u8, copy_len, crate::host::StepFrom::FillTable);
                inc_promoted_srv(10);
                return Ok(self.bind_srv_snapshot(cache_key, Some(sg), zeros));
            }
            if !direct_ok
                && shadow.pieces_buffer()
                && let Some(from) = crate::pieces::readable_unwritten(address, copy_len, crate::pieces::Reader::Constants)
                && let Some((_, _, sg, to)) = list.scratch_view(need)
            {
                // SAFETY: `to` is mapped for `need` bytes on an upload heap.
                let scratch = unsafe { std::slice::from_raw_parts_mut(to, need as usize) };
                if let Some(binding) = self.pad_unwritten_piece(cache_key, from, copy_len as usize, sg, scratch) {
                    if sg == 0 {
                        *steady_out = false;
                    }
                    inc_promoted_srv(10);
                    return Ok(binding);
                }
            }
            if shadow.only_held() {
                shadow.owned_use(list, address, refresh_len, Ask::sized(Who::TableSrv, refresh_len));
            } else {
                shadow.refresh(list, address, refresh_len, Ask::sized(Who::TableSrv, refresh_len));
            }
            if direct_ok {
                let ans = (gpu - u64::from(bias), bias);
                self.srv_gpu_cache.insert(cache_key, ans);
                inc_promoted_srv(5);
                return Ok(ans);
            }
            if copy_len == 0 && crate::host::shadow_pad_elide() {
                return Ok(zeros(PromotedNull::Missed));
            }
            inc_promoted_srv(6);
            let gpu = list.card_srv_padded(&shadow, address, copy_len, need);
            return Ok(self.bind_srv_snapshot(cache_key, gpu, zeros));
        }
        // try_buffer_copy also returns None for a valid buffer whose
        // backing copy isn't available yet. Only the descriptor is stable.
        let why = match crate::descriptor::host::buffer_range(&view) {
            Some((at, len)) if len != 0 && at.is_multiple_of(4) && !crate::shadow::in_null_page(at) => PromotedNull::Missed,
            _ => PromotedNull::Described,
        };
        Ok(zeros(why))
    }

    /// Lazily allocates (at most once per `(heap_key, encoded_shape)` per list)
    /// a shape-matched null SRV slot in `host`.
    fn null_srv_of_shape(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        encoded_shape: u8,
    ) -> Option<u32> {
        if let Some(&slot) = self.null_shape_slots.get(&(heap_key, encoded_shape)) {
            return Some(slot);
        }
        let slot = self.single(heap_key, host)?;
        host.null_srv_of_shape(slot, encoded_shape);
        self.null_shape_slots.insert((heap_key, encoded_shape), slot);
        Some(slot)
    }

    /// Lazily allocates (at most once per shape per list) a null texture UAV
    /// slot of `encoded_shape` in `host`, for a promoted table UAV whose
    /// entry holds no unordered access view of that kind.
    fn null_uav_of_shape(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        encoded_shape: u8,
    ) -> Option<u32> {
        // (No SRV shape has this bit: the two kinds share the map.)
        let key = (heap_key, (encoded_shape & 0x3F) | crate::descriptor::host::UAV_SHAPE);
        if let Some(&slot) = self.null_shape_slots.get(&key) {
            return Some(slot);
        }
        let slot = self.single(heap_key, host)?;
        host.null_uav_of_shape(slot, encoded_shape);
        self.null_shape_slots.insert(key, slot);
        Some(slot)
    }

    /// The null slot a promoted table view of `kind` and `encoded_shape`
    /// binds where its entry holds no such view.
    fn null_view_of_shape(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        encoded_shape: u8,
        kind: ResourceType,
    ) -> Option<u32> {
        if kind == ResourceType::Uav {
            inc_promoted_more(UAV_NULL, 1);
            self.null_uav_of_shape(heap_key, host, encoded_shape)
        } else {
            self.null_srv_of_shape(heap_key, host, encoded_shape)
        }
    }

    /// [`Self::null_view_of_shape`] as a promoted table view's answer,
    /// `(slot, bias)`. A [`PromotedNull::Missed`] null also clears
    /// `steady_out`, so the promoted stage cache never replays it.
    fn promoted_null(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        encoded_shape: u8,
        kind: ResourceType,
        why: PromotedNull,
        steady_out: &mut bool,
    ) -> Option<(u32, u32)> {
        why.mark(steady_out);
        let slot = self.null_view_of_shape(heap_key, host, encoded_shape, kind)?;
        Some((slot, 0))
    }

    /// `n` consecutive dynamic slots of `host` for a bundle, held until
    /// the list is reset: cut from a run taken [`BUNDLE_SLOTS_AT_ONCE`] at
    /// once (one lock of the heap's allocator per run, not per bundle).
    fn bundle_run(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap, n: u32) -> Option<u32> {
        if n == 0 {
            return None;
        }
        if let Some(first) = self.bundle_slots.run(heap_key, n)
            .or_else(|| self.singles.run(heap_key, n))
        {
            return Some(first);
        }
        let (first, taken) = host.dynamic_batch(n, BUNDLE_SLOTS_AT_ONCE)?;
        // The unused tail still belongs to this list. Keep it available for
        // single descriptors rather than stranding it behind the next bundle.
        if self.bundle_slots.remaining.len() > self.singles.remaining.len() {
            std::mem::swap(&mut self.singles, &mut self.bundle_slots);
        }
        self.dynamic.push((heap_key, first, taken));
        self.bundle_slots = SingleSlots { heap: heap_key, remaining: first + n..first + taken };
        Some(first)
    }

    /// The first of the consecutive slots that hold the views of `bundle`
    /// (a stage's bundle of promoted table SRVs/UAVs): each view resolved as a
    /// table view of its own is ([`Self::promoted_table_view_slot`], with
    /// all it does to make the view's memory readable, at every bind), and
    /// the slots it names copied into a run, once per distinct set of
    /// slots per list.
    #[allow(clippy::too_many_arguments)]
    fn promoted_bundle_slot(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: bool,
        compute: bool,
        bundle: &crate::pipeline::host::BundlePlan,
        kind: ResourceType,
        shifts_out: &mut u32,
        steady_out: &mut bool,
    ) -> Option<u32> {
        let count = usize::from(bundle.count);
        let mut slots = std::mem::take(&mut self.bundle_scratch);
        slots.clear();
        slots.resize(count, u32::MAX);
        let mut all = resolve_bundle_entries(
            bundle,
            &mut slots,
            shifts_out,
            steady_out,
            |table_slot, entry, encoded_shape, steady| {
                self.promoted_table_view_slot(
                    list, host, heap, heap_key, staged_here, compute, table_slot, entry, encoded_shape, kind, steady,
                )
            },
        );
        // A register of the range the shader does not declare: a null view.
        if all && slots.contains(&u32::MAX) {
            let null = if kind == ResourceType::Uav {
                self.null_uav_of_shape(heap_key, host, 2)
            } else {
                self.null_srv_of_shape(heap_key, host, 2)
            };
            match null {
                Some(null) => slots.iter_mut().filter(|s| **s == u32::MAX).for_each(|s| *s = null),
                None => all = false,
            }
        }
        // Promoted descriptors bypass the bindless list. Check even on
        // cache hits and contiguous runs, without changing slot lifetimes.
        #[cfg(feature = "diagnostics")]
        if all && crate::shows::stale_any() {
            crate::shows::listed(&slots, |slot| host.cpu(slot).ptr, || {
                format!("promoted table on pipeline {:#x}", self.pipeline)
            });
        }
        static RUNS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // Each slot already has the same list lifetime as an individual
        // promoted table. All readability/ownership work above still runs.
        if all && *RUNS.get_or_init(|| opt_flag("LARP_BUNDLE_RUNS"))
            && let Some(first) = contiguous_bundle(&slots)
        {
            self.bundle_scratch = slots;
            inc_promoted_more(BUNDLE_HIT, 1);
            return Some(first);
        }
        self.finish_bundle(slots, heap_key, kind, all, |state, sources| {
            let first = state.bundle_run(heap_key, host, sources.len() as u32)?;
            host.copy_bundle(first, sources);
            Some(first)
        })
    }

    fn finish_bundle(
        &mut self,
        mut slots: BundleSlots,
        heap_key: usize,
        kind: ResourceType,
        all: bool,
        copy: impl FnOnce(&mut Self, &[u32]) -> Option<u32>,
    ) -> Option<u32> {
        let count = slots.len();
        let first = if all {
            slots.push(heap_key as u32);
            slots.push(((heap_key as u64 >> 32) as u32) ^ if kind == ResourceType::Uav { 0x8000_0000 } else { 0 });
            // A shorter table may start in the middle of an earlier
            // immutable copy. Match the full heap/kind tag and every slot
            // (including holes). Bound the scan even after a busy list.
            static SUBRANGES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let cached = self.bundle_cache.get(slots.as_slice()).copied().or_else(|| {
                if count == 0 || self.bundle_cache.capacity() > 32
                    || !*SUBRANGES.get_or_init(|| opt_flag("LARP_BUNDLE_SUBRANGES"))
                {
                    return None;
                }
                self.bundle_cache.iter().filter_map(|(key, &first)| {
                    if key.len() <= slots.len() || !key.ends_with(&slots[count..]) {
                        return None;
                    }
                    let offset = key[..key.len() - 2].windows(count)
                        .position(|part| part == &slots[..count])?;
                    first.checked_add(offset as u32)
                }).min()
            });
            match cached {
                Some(first) => {
                    inc_promoted_more(BUNDLE_HIT, 1);
                    Some(first)
                }
                None => copy(self, &slots[..count]).map(|first| {
                    inc_promoted_more(BUNDLE_MADE, 1);
                    inc_promoted_more(BUNDLE_VIEWS, count as u64);
                    self.bundle_cache.insert(slots.clone(), first);
                    first
                }),
            }
        } else {
            None
        };
        self.bundle_scratch = slots;
        first
    }

    /// The bound host sampler heap's handle at sampler `first` of the
    /// title's sampler table at root parameter `table_slot`: where a
    /// promoted sampler table of `count` samplers starts.
    fn promoted_sampler_table_gpu(&self, compute: bool, table_slot: u8, first: u32, count: u8) -> Option<u64> {
        inc_promoted_more(SAMPLER_TABLES, 1);
        let table = match self.roots_ref(compute).get(usize::from(table_slot)) {
            Some(&Root::Table(table)) => Some(table),
            _ => None,
        };
        let of_table = table.and_then(|table| {
            let heap = self.heap_of(table)?;
            let host = heap.host()?;
            Some((host, heap.index(table)?))
        });
        let (host, index) = match of_table {
            Some((host, index)) if host.is_sampler() => (host, index.saturating_add(first)),
            _ => {
                let bound = self.heaps[1];
                if bound == 0 {
                    return None;
                }
                let host = crate::descriptor::heap(bound as This).host()?;
                if !host.is_sampler() {
                    return None;
                }
                (host, first)
            }
        };
        let last = host.count().saturating_sub(u32::from(count));
        if index > last {
            inc_promoted_more(SAMPLER_MOVED, 1);
        }
        Some(host.gpu_handle(index.min(last)).ptr)
    }

    /// Keep the raw view for subsequent binds on this list. This first bind
    /// resolved upload storage or refreshed a shadow, so the stage must
    /// resolve again before it can replay the per-list slot.
    fn insert_promoted_raw_srv(
        &mut self,
        key: (usize, u32, u32, u8),
        slot: u32,
        bias: u32,
        steady_out: &mut bool,
    ) -> (u32, u32) {
        *steady_out = false;
        self.table_srv_slot_cache.insert(key, PromotedTableSlot::buffer(slot, bias));
        inc_promoted_table_srv(3);
        (slot, bias)
    }

    fn cached_placeholder(&self, key: (usize, u32, u32, u8), steady_out: &mut bool) -> Option<(u32, u32)> {
        let cached = self.placeholder_slots.get(&key)?;
        *steady_out = false;
        Some((cached.slot, cached.bias))
    }

    /// A shape-matched placeholder may be copied into a bundle, but must
    /// never make the stage replayable, even if readable() found a texture.
    fn bind_promoted_held(
        &mut self,
        key: (usize, u32, u32, u8),
        binding: PromotedTableSlot,
        made: HeldViewKind,
        uav: bool,
        steady_out: &mut bool,
    ) -> (u32, u32) {
        if made == HeldViewKind::Placeholder {
            *steady_out = false;
            self.placeholder_slots.insert(key, PlaceholderSlot { slot: binding.slot, bias: binding.bias });
        } else {
            if binding.steady.is_none() || uav {
                *steady_out = false;
            }
            self.table_srv_slot_cache.insert(key, binding);
        }
        (binding.slot, binding.bias)
    }

    /// Resolves a promoted 1-DWORD descriptor-table view (`space2`)
    /// `(table_slot, entry, encoded_shape)`, an SRV (Tier-3) or a
    /// UAV (`kind`), to the shape-verified host slot that shows it and the
    /// byte bias of a raw buffer view: `(slot, bias)`.
    #[allow(clippy::too_many_arguments)]
    fn promoted_table_view_slot(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: bool,
        compute: bool,
        table_slot: u8,
        entry: u32,
        encoded_shape: u8,
        kind: ResourceType,
        steady_out: &mut bool,
    ) -> Option<(u32, u32)> {
        use crate::descriptor::{DecodedRecord, stage};
        let uav = kind == ResourceType::Uav;
        let is_raw_view = (encoded_shape & 0x3F) == 11;
        let is_raw_srv = is_raw_view && !uav;
        let is_raw_uav = is_raw_view && uav;
        // What the slot must show: the DXIL shape, of an unordered access
        // view for a UAV.
        let base_shape = if uav {
            (encoded_shape & 0x3F) | crate::descriptor::host::UAV_SHAPE
        } else {
            encoded_shape & 0x7F
        };
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(table_slot)) else {
            if uav {
                inc_promoted_more(UAV_NO_ROOT, 1);
            }
            inc_promoted_table_srv(7);
            return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
        };
        if entry >= entries_in(heap, table) {
            if uav {
                inc_promoted_more(UAV_OUTSIDE_TABLE, 1);
            }
            inc_promoted_table_srv(7);
            return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
        }
        let words = self.promoted_record_words(compute, table_slot, entry, table);
        let Some(decoded) = crate::descriptor::record_from_words(words) else {
            if uav {
                inc_promoted_more(UAV_NO_RECORD, 1);
            }
            inc_promoted_table_srv(7);
            return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
        };
        let r = match decoded {
            DecodedRecord::Staged(r) => r,
            DecodedRecord::Constant(address, size) if is_raw_srv => {
                if address == 0 || size == 0 || !address.is_multiple_of(4) {
                    inc_promoted_table_srv(7);
                    return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
                }
                *steady_out = false;
                // Check ownership even on a CPU cache hit. A card snapshot
                // can change without a refresh epoch bump (defer_refresh).
                if let Some(shadow) = self.promoted_constant_shadow(list, address, u64::from(size)).ok()? {
                    let (buf, off) = list.card_constants_at(shadow, address, u64::from(size))?;
                    let slot = self.single(heap_key, host)?;
                    host.raw_at(slot, &buf, off, u64::from(size));
                    inc_promoted_table_srv(3);
                    return Some((slot, 0));
                }
                self.prepare_cbv_cache(list.refresh_key(), list.indirect_epoch(), stage::seq());
                let key = (heap_key, address, size);
                if let Some(&slot) = self.const_raw_srv.get(&key) {
                    inc_promoted_table_srv(9);
                    return Some((slot, 0));
                }
                if let Some((buf, off, _, to)) = list.scratch_view(u64::from(size)) {
                    let buf = buf.to_owned();
                    list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
                    let slot = self.single(heap_key, host)?;
                    host.raw_at(slot, &buf, off, u64::from(size));
                    self.const_raw_srv.insert(key, slot);
                    inc_promoted_table_srv(3);
                    return Some((slot, 0));
                }
                inc_promoted_table_srv(7);
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Missed, steady_out);
            }
            DecodedRecord::Constant(..) => {
                inc_promoted_table_srv(8);
                note_shape_mismatch(uav, base_shape, 0);
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
            }
        };

        // Fast path 1 (RawBuffer on fed graphics heap): zero copies, zero barriers,
        // exact hardware `NumElements` bounds checking on `copy.buffer()`.
        if is_raw_srv && let Some((at, len)) = stage::carried_bytes(&r) {
            if len == 0 || !at.is_multiple_of(4) {
                inc_promoted_table_srv(7);
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
            }
            let fed_key = (heap_key, at, len);
            if let Some(&(slot, bias)) = self.fed_table_srv_cache.get(&fed_key) {
                inc_promoted_table_srv(0);
                return Some((slot, bias));
            }
            if let Some(copy) = crate::heapfeed::copy_holding(at, u64::from(len)) {
                let offset = copy.offset(at);
                let bias = (offset & 15) as u32;
                let avail = copy.left(at).min(u64::from(len));
                if offset >= u64::from(bias) && avail > 0 {
                    hold_fed_once(&mut self.fed_held, list, copy, at, avail, Who::TableSrv);
                    let slot = self.single(heap_key, host)?;
                    host.raw_at(slot, &copy.buffer, offset - u64::from(bias), avail + u64::from(bias));
                    self.fed_table_srv_cache.insert(fed_key, (slot, bias));
                    inc_promoted_table_srv(1);
                    return Some((slot, bias));
                }
            }
            inc_promoted_table_srv(7);
            return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Missed, steady_out);
        }

        static ARRAYS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let adapt = |actual| matches!((base_shape, actual), (7, 2) | (0x47, 0x42))
            && *ARRAYS.get_or_init(|| opt_flag("LARP_ARRAY_VIEWS"));
        // Fast path 2: staged descriptor in `HostHeap` (`stage::quick` 1-load check).
        if staged_here
            && let Some(q) = stage::quick(&r)
            && let Some(n) = stage::numbered(q.index)
            && self.seen.named.test(n)
            && self.seen.ready(list, n, kind, q.texture).is_some()
        {
            let actual = host.slot_shape(q.index);
            if actual == base_shape {
                let bias = if is_raw_view { u32::from(host.slot_shift(q.index)) } else { 0 };
                inc_promoted_table_srv(if is_raw_srv { 2 } else { 4 });
                return Some((q.index, bias));
            }
            let raw_reinterpreted = (is_raw_uav && actual == (crate::descriptor::host::UAV_SHAPE | 10))
                || (is_raw_srv && actual == 10);
            if !adapt(actual) && !raw_reinterpreted {
                inc_promoted_table_srv(8);
                note_shape_mismatch(uav, base_shape, actual);
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
            }
        }

        // Fast path 3: `stage::take` + `readable` (first use of this view on this list).
        let mut already_readable = false;
        let mut raw_reinterpreted_srv = false;
        let fallback_view = if staged_here {
            match promoted_take(stage::take(&r, &self.live), steady_out)? {
                PromotedTake::Staged(taken) => {
                    let index = taken.index();
                    let n = stage::numbered(index);
                    if let Some(n) = n {
                        self.seen.named.set(n);
                    }
                    let texture = taken.is_texture();
                    #[cfg(feature = "diagnostics")]
                    let why = taken.why();
                    #[cfg(not(feature = "diagnostics"))]
                    let why = 0u8;
                    let mut view_steady = n.and_then(|n| self.seen.ready(list, n, kind, texture)).is_some();
                    if !view_steady
                        && let Some(steady) = readable(list, kind, taken.view(), Some(&taken)).ok()?
                        && let Some(n) = n
                        && why == 0
                    {
                        self.seen.made_ready(list, n, steady);
                        view_steady = true;
                    }
                    let actual = host.slot_shape(index);
                    if actual == base_shape {
                        if !view_steady || uav {
                            *steady_out = false;
                        }
                        let bias = if is_raw_view { u32::from(host.slot_shift(index)) } else { 0 };
                        inc_promoted_table_srv(if is_raw_srv { 2 } else { 5 });
                        return Some((index, bias));
                    }
                    // Xbox raw buffer loads, stores and atomics execute natively on typed
                    // buffers (e.g. `R32_UINT`, shape `10` / `UAV_SHAPE | 10`). Re-create
                    // a cached raw view (`R32_TYPELESS | FLAG_RAW`, shape `11` /
                    // `UAV_SHAPE | 11`) over the same shadow copy.
                    if is_raw_uav && actual == (crate::descriptor::host::UAV_SHAPE | 10) {
                        *steady_out = false;
                        already_readable = true;
                        Some(taken.view().clone())
                    } else if is_raw_srv && actual == 10 {
                        if !view_steady {
                            *steady_out = false;
                        }
                        already_readable = true;
                        raw_reinterpreted_srv = true;
                        Some(taken.view().clone())
                    } else if adapt(actual) {
                        if !view_steady {
                            *steady_out = false;
                        }
                        already_readable = true;
                        array_view(taken.view(), base_shape)
                    } else {
                        inc_promoted_table_srv(8);
                        note_shape_mismatch(uav, base_shape, actual);
                        return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
                    }
                }
                PromotedTake::Direct(view) => Some(view),
                PromotedTake::Null => {
                    if uav {
                        inc_promoted_more(UAV_STAGE_FAILED, 1);
                    }
                    inc_promoted_table_srv(7);
                    return self.null_view_of_shape(heap_key, host, encoded_shape, kind).map(|slot| (slot, 0));
                }
            }
        } else {
            crate::descriptor::view_of_record(&r)
        };

        // Fallback path: non-staged, second-heap, or raw-reinterpreted typed buffer UAV,
        // cached per list.
        let Some(view) = fallback_view else {
            if uav {
                inc_promoted_more(UAV_NO_VIEW, 1);
            }
            inc_promoted_table_srv(7);
            return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Missed, steady_out);
        };
        let slot_key = (heap_key, r.i, r.generation, if uav { base_shape } else { encoded_shape });
        if let Some(cached) = self.table_srv_slot_cache.get_mut(&slot_key) {
            let binding = cached
                .reuse(kind, already_readable, list.texture_writes(), || readable(list, kind, &view, None))
                .ok()?;
            if cached.steady.is_none() || uav {
                *steady_out = false;
            }
            inc_promoted_table_srv(if is_raw_srv { 9 } else { 6 });
            return Some(binding);
        }
        if let Some(binding) = self.cached_placeholder(slot_key, steady_out) {
            inc_promoted_table_srv(if is_raw_srv { 9 } else { 6 });
            return Some(binding);
        }
        if is_raw_srv {
            if !self.upload_blocks.is_empty()
                && let Some((address, len)) = crate::descriptor::host::buffer_range(&view)
                && len >= 4
                && address.is_multiple_of(4)
                && self.in_upload_block(address)
                && let Some((buf, offset, block_left)) = self.upload_view_resource(list, address)
            {
                let bias = (offset & 15) as u32;
                let avail = u64::from(len).min(block_left);
                if offset >= u64::from(bias) && avail >= 4 {
                    let slot = self.single(heap_key, host)?;
                    host.raw_at(slot, &buf, offset - u64::from(bias), avail + u64::from(bias));
                    return Some(self.insert_promoted_raw_srv(slot_key, slot, bias, steady_out));
                }
            }
            if let Some((shadow, address, len)) = crate::descriptor::host::try_buffer_copy(&view).ok()?
                && len >= 4
                && address.is_multiple_of(4)
                && !crate::shadow::in_null_page(address)
            {
                let refresh_len = len.min(shadow.left(address));
                if refresh_len >= 4 {
                    // Always hold/refresh the shadow resolved here (even when `already_readable`
                    // was set for a staged view) in case a concurrent remap switched copies.
                    if shadow.only_held() {
                        shadow.owned_use(list, address, refresh_len, Ask::sized(Who::TableSrv, refresh_len));
                    } else {
                        shadow.refresh(list, address, refresh_len, Ask::sized(Who::TableSrv, refresh_len));
                    }
                    let offset = shadow.offset(address);
                    let bias = (offset & 15) as u32;
                    if offset >= u64::from(bias) {
                        let slot = self.single(heap_key, host)?;
                        host.raw_at(
                            slot,
                            &shadow.buffer,
                            offset - u64::from(bias),
                            refresh_len + u64::from(bias),
                        );
                        return Some(self.insert_promoted_raw_srv(slot_key, slot, bias, steady_out));
                    }
                }
            }
            if raw_reinterpreted_srv {
                inc_promoted_table_srv(8);
                note_shape_mismatch(uav, base_shape, 10);
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Missed, steady_out);
            }
        }
        let slot = self.single(heap_key, host)?;
        let made = if is_raw_uav {
            host.make_held_raw_uav(slot, &view)
        } else {
            host.make_held(slot, &view)
        };
        let made = self.finish_held_view(heap_key, slot, made).ok()?;
        // The staged path tracks its own readiness in Seen.
        let steady = if already_readable { None } else { readable(list, kind, &view, None).ok()? };
        let actual = host.slot_shape(slot);
        if actual == base_shape {
            let bias = if is_raw_view { u32::from(host.slot_shift(slot)) } else { 0 };
            let binding = PromotedTableSlot { slot, bias, steady, texture_writes: list.texture_writes() };
            inc_promoted_table_srv(if is_raw_srv { 3 } else { 6 });
            return Some(self.bind_promoted_held(slot_key, binding, made, uav, steady_out));
        }
        inc_promoted_table_srv(8);
        note_shape_mismatch(uav, base_shape, actual);
        // A view made just now that shows another shape (e.g. a placeholder
        // for a view the host could not make yet): resolve again next bind.
        self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Missed, steady_out)
    }

    /// The view tables the stage of `t` reads, as lists of host view slots
    /// in the host list's scratch memory ([`Built`]). Returns the handle of
    /// the raw view of the scratch chunk that holds them (`t<SLOT_TABLES>`)
    /// and puts into `made`, by root parameter, each table's user-data
    /// dword: its list's byte offset in the chunk times 8. None if the stage
    /// cannot run (no view heap, a table nothing described, no scratch
    /// memory, no single slot); `made` is then as it was. `plan`: the
    /// stage's tables, as its host pipeline laid them out.
    #[allow(clippy::too_many_arguments)]
    fn table_lists(
        &mut self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        list_ctx: Option<(&crate::descriptor::Heap, &crate::descriptor::host::HostHeap, usize, bool, u64, u64)>,
        made: &mut Vec<(u8, u32)>,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(feature = "diagnostics")]
        let _whole = (drawstat::span(drawstat::TABLES, drawstat::TABLES_T), drawstat::span(drawstat::LIST_BINDS, drawstat::LIST_T));
        let handle = self.with_table_scratch(|state, scratch| {
            state.stage_lists(list, t, plan, compute, list_ctx, made, scratch)
        });
        #[cfg(feature = "diagnostics")]
        if handle.is_none() {
            drawstat::add(drawstat::LIST_DROPPED, 1);
        }
        handle
    }

    #[inline]
    fn with_table_scratch<T>(&mut self, bind: impl FnOnce(&mut Self, &mut TableScratch) -> T) -> T {
        let mut scratch = self.scratch.tables.take().unwrap_or_default();
        scratch.words.clear();
        scratch.starts.clear();
        let result = bind(self, &mut scratch);
        // The views are needed only while making this stage's lists.
        scratch.twins.clear();
        self.scratch.tables = Some(scratch);
        result
    }

    /// [`State::table_lists`], with the bind's vectors: the words of the
    /// stage's own lists, where it reads each table's list, the entries a
    /// table selects.
    ///
    /// A table's list is built at the first bind that reads it and found at
    /// later ones ([`State::stand`]). The stage reads it as it is, unless it
    /// is shown the unsigned twin of a view at an entry (`crate::halves`),
    /// reads an entry named by its bytes' place that its program does not
    /// take so ([`bytes_word`]), or names or selects an entry at or past the
    /// table's size: then it reads a list of its own, made at this bind, the
    /// table's with the twins and those entries' views in place and the null
    /// slot past the table's end.
    ///
    /// The stage reads its lists through one raw view of a scratch chunk: a
    /// list that lies in another chunk than the bind's is copied into it,
    /// its words only, and lies there from then on.
    #[allow(clippy::too_many_arguments)]
    fn stage_lists(
        &mut self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        list_ctx: Option<(&crate::descriptor::Heap, &crate::descriptor::host::HostHeap, usize, bool, u64, u64)>,
        made: &mut Vec<(u8, u32)>,
        scratch: &mut TableScratch,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let TableScratch { words, starts, selected, twins, viewed, kinds, snapshot } = scratch;
        let Some((heap, host, heap_key, staged_here, list_id, live_serial)) = list_ctx else {
            if self.heaps[0] == 0 {
                once!("draw: dropped, a stage reads its tables through lists without a bound view heap");
            }
            return None;
        };
        // The counts the lists stand under, before any record's slot is
        // loaded. Earlier stages can move staged slots or write texture UAVs.
        let now = {
            self.seen.textures_now(list);
            Counts {
                moved: crate::descriptor::stage::moved(),
                buffers: self.seen.buffers_emptied,
                textures: self.seen.textures_emptied,
                objects: self.seen.objects_emptied,
            }
        };
        if !t.host.half_views.is_empty() {
            crate::halves::add(crate::halves::N::Binds, 1);
        }
        let mut last_own_cache_key: Option<(usize, u64, usize)> = None;
        for table_plan in &plan.tables {
            let slot = table_plan.slot;
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            // A table of another heap (samplers): as without lists, its
            // entries' host slots made from the title's records. (The view
            // heap is the bound heap `heap_of` asks first, and the other
            // is a sampler heap: the table is of the view heap exactly
            // when it lies in it.)
            let Some(first) = heap.index(table) else {
                self.mirror_sampler_used(list, &table_plan.used, compute);
                continue;
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::LIST_TABLES, 1);
            let described = self.table_slots[usize::from(compute)]
                .get(usize::from(slot))
                .filter(|s| s.table == table)
                .map_or(Described::None, |s| s.described);
            let at = match described {
                Described::None => {
                    once!(
                        slot,
                        table = format_args!("{table:#x}"),
                        "descriptor table: a draw or dispatch reads one nothing described (not the table of its \
                         thread's last fill, not a persistent table), it is dropped"
                    );
                    crate::tablefill::add(crate::tablefill::N::Dropped, 1);
                    return None;
                }
                Described::Transient(_) => At::Slot(slot),
                Described::Persistent(i) => At::Persistent(i),
            };
            // The entries the stage reads beside those it names: those it
            // selects by a root constant, those it moves halves through (a
            // range of several views names only its first).
            let picks: &[u32] = if table_plan.indexed.is_empty() && table_plan.halves.last().is_none_or(|&k| k < LIST_MOST) {
                &table_plan.halves
            } else {
                selected.clear();
                selected.extend(table_plan.indexed.iter().map(|index| {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                }));
                selected.extend_from_slice(&table_plan.halves);
                selected.sort_unstable();
                selected.dedup();
                if selected.last().is_some_and(|&k| k >= LIST_MOST) {
                    once!(slot, "table entry: one selected past the most a list holds is not written");
                    selected.retain(|&k| k < LIST_MOST);
                }
                &selected[..]
            };
            let reads = Reads {
                named: &table_plan.named,
                bits: &table_plan.named_bits,
                picks,
                slot_bits: (!table_plan.every_slot).then_some(table_plan.slot_bits.as_slice()),
            };
            let reach = (table_plan.named.len() as u32).max(picks.last().map_or(0, |&k| k + 1));
            // A transient bind can read its half views directly. A persistent
            // bind needs the same guarded snapshot for halves and entries.
            let writes = match described {
                Described::Persistent(i) => crate::tablefill::writes(i),
                _ => 0,
            };
            if self.own_cache_list != list_id {
                self.own_cache_list = list_id;
                self.own_table_cache.clear();
            }
            let single_table_stage = plan.tables.len() == 1;
            let table_plan_ptr = std::ptr::from_ref(table_plan) as usize;
            let persistent = matches!(described, Described::Persistent(_));
            // The diagnostic check reads constant records as well. Use the
            // same guarded snapshot as the rest of a persistent bind.
            #[cfg(feature = "diagnostics")]
            let check_constants = persistent && !table_plan.constant_reads.is_empty();
            #[cfg(not(feature = "diagnostics"))]
            let check_constants = false;
            // Borrow just the list storage, leaving the live guard and own
            // table cache available while preparing this stage's placement.
            let existing = match at {
                At::Slot(i) => self.table_slots[usize::from(compute)].get_mut(usize::from(i)).map(|s| s.built.as_mut()),
                At::Persistent(i) if (i as usize) < PERSISTENT_FAST => {
                    self.persistent_fast.get_mut(i as usize).and_then(Option::as_deref_mut)
                }
                At::Persistent(i) => self.persistent.get_mut(&i).map(Box::as_mut),
            };
            let cacheable = cfg!(not(feature = "diagnostics")) && single_table_stage && picks.is_empty();
            let mut cached_own = None;
            let mut rebuilt = None;
            let stood;
            let built: &Built = if let Some(built) = existing
                && !check_constants
                && built.made
                && built.part == self.part
                && built.list == list_id
                && built.live == live_serial
                && built.heap == heap_key
                && built.writes == writes
                && built.reuse_standing(now, reads, reach, persistent, &table_plan.half_dwords, |chunk, offset| {
                    if cacheable {
                        cached_own = self.own_table_cache.get(&(chunk, offset, table_plan_ptr)).copied();
                    }
                    cached_own.is_some()
                })
            {
                stood = Some(());
                built
            } else {
                let lent = self.lent.take().unwrap_or_default();
                let mut built = std::mem::replace(self.built_mut(compute, at), lent);
                stood = self.try_stand(&mut built, |state, built| {
                    state.stand(
                        list, host, heap, heap_key, staged_here, (table, first, described), now, reads,
                        built, snapshot, &table_plan.half_dwords,
                    )
                });
                rebuilt.insert(built)
            };
            // Extract standing-list metadata directly from `built` before
            // putting it back, avoiding a redundant third `built_ref` lookup.
            let len = built.words.len();
            let (b_chunk, b_offset, b_count) = (built.chunk, built.offset, built.count);
            twins.clear();
            if stood.is_some() && !table_plan.half_dwords.is_empty() {
                half_twins(heap, &self.live, table, &table_plan.half_dwords, persistent.then_some(snapshot.halves.as_slice()), twins);
            }
            viewed.clear();
            let takes_slots = stood.is_some() && reads.needs_byte_views(&built.bytes);
            let pack_shifts = stood.is_some() && t.host.packed_shifts && !built.shifted.is_empty();
            if cached_own.is_none() && (takes_slots || pack_shifts) && cacheable && twins.is_empty() && reach as usize <= len {
                cached_own = self.own_table_cache.get(&(b_chunk, b_offset, table_plan_ptr)).copied();
            }
            if takes_slots && cached_own.is_none() {
                viewed.extend(built.bytes.iter().filter_map(|&k| {
                    let slot = table_plan.slot_bits.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0);
                    if !(table_plan.every_slot || slot) || !reads.has(k) {
                        return None;
                    }
                    let entry = usize::from(*built.at.get(k as usize)?).checked_sub(1)?;
                    Some((k, entry_kind(*built.entries.get(entry)?), entry))
                }));
            }
            let needs_own = !twins.is_empty() || !viewed.is_empty() || pack_shifts;
            let placed = built.placement(slot, at, reach, needs_own, cached_own);
            let own_start = if stood.is_some() && placed.is_none() {
                let start = words.len();
                words.extend_from_slice(&built.words);
                words.resize(start + len.max(reach as usize), host.title_null());
                if t.host.packed_shifts {
                    for &(k, sh2) in &built.shifted {
                        if let Some(w) = words.get_mut(start + k as usize)
                            && *w & larp_shader::emit::BYTES_IN_HEAP == 0
                        {
                            *w |= u32::from(sh2) << larp_shader::emit::SHIFT_PACK_SHIFT;
                        }
                    }
                }
                kinds.clear();
                kinds.extend(twins.iter().map(|(k, ..)| {
                    built.entries.iter().find(|&&e| e & crate::tablefill::INDEX == *k).copied().map(entry_kind)
                }));
                Some(start)
            } else {
                None
            };
            if let Some(built) = rebuilt {
                self.lent = Some(std::mem::replace(self.built_mut(compute, at), built));
            }
            stood?;
            if let Some(placed) = placed {
                starts.push(placed);
            } else {
                if reach > b_count {
                    once!(
                        slot,
                        reach,
                        count = b_count,
                        "table entry: a stage names or selects one at or past the table's size, it reads the null \
                         slot"
                    );
                }
                let start = own_start.unwrap();
                if !twins.is_empty() {
                    crate::halves::add(crate::halves::N::Fresh, 1);
                }
                self.try_table_slots(|state| {
                    for ((k, view, twin), &kind) in twins.iter().zip(kinds.iter()) {
                        let Some(kind) = kind else {
                            continue;
                        };
                        let word = state.twin_entry(list, host, heap_key, view, twin, kind)?;
                        if let Some(w) = words.get_mut(start + *k as usize) {
                            *w = word;
                        }
                    }
                    if table_plan.every_slot {
                        crate::tablefill::add(crate::tablefill::N::ByteViewsEvery, viewed.len() as u64);
                    }
                    for &(k, kind, entry) in viewed.iter() {
                        let record = if persistent {
                            snapshot.entries[entry]
                        } else {
                            crate::descriptor::record_words(table + u64::from(k) * 32)
                        };
                        let mut word = state.view_entry(list, host, heap_key, record, kind)?;
                        if t.host.packed_shifts {
                            let sh = host.slot_shift(word);
                            if sh != 0 && sh < 16 {
                                word |= u32::from(sh >> 2) << larp_shader::emit::SHIFT_PACK_SHIFT;
                            }
                        }
                        if let Some(w) = words.get_mut(start + k as usize) {
                            *w = word;
                        }
                    }
                    Some(())
                })?;
                starts.push(Placed { slot, source: Source::Own(start), len: words.len() - start, chunk: 0, offset: 0 });
                if cfg!(not(feature = "diagnostics"))
                    && single_table_stage
                    && twins.is_empty()
                    && (!viewed.is_empty() || pack_shifts)
                    && picks.is_empty()
                    && reach as usize <= len
                {
                    last_own_cache_key = Some((b_chunk, b_offset, table_plan_ptr));
                }
            }
            // Diagnostics: the constant views in the heap view this stage
            // reads past their size (`crate::constcheck::read_past`).
            #[cfg(feature = "diagnostics")]
            if let Some(placed) = starts.last() {
                for &(dword, end, computed) in &table_plan.constant_reads {
                    let k = (dword / 8) as usize;
                    let word = match placed.source {
                        Source::Table(at) => self.built_ref(compute, at).words.get(k).copied(),
                        Source::Own(start) => words[start..start + placed.len].get(k).copied(),
                    };
                    if !word.is_some_and(|w| w & larp_shader::emit::CONSTANTS_IN_HEAP != 0) {
                        continue;
                    }
                    let view = if persistent {
                        self.built_ref(compute, at).at.get(k).and_then(|&i| {
                            let entry = usize::from(i).checked_sub(1)?;
                            decoded_view(crate::descriptor::record_from_words(snapshot.entries[entry]))
                        })
                    } else {
                        crate::descriptor::view(table + k as u64 * 32)
                    };
                    if let Some(View::Constant(address, size)) = view {
                        let place = (std::ptr::from_ref(t) as usize, slot, dword);
                        crate::constcheck::read_past(place, address, size, end, computed, || program_of(self.pipeline, t));
                    }
                }
            }
        }
        // A stage that reads no view table here still reads its view.
        let lone = starts.is_empty();
        if lone {
            words.push(host.title_null());
            starts.push(Placed { slot: 0, source: Source::Own(0), len: 1, chunk: 0, offset: 0 });
        }
        // The stage's own lists, together.
        if !words.is_empty() {
            let (chunk, offset) = self.put(list, heap_key, host, words)?;
            for p in starts.iter_mut() {
                if let Source::Own(start) = p.source {
                    (p.chunk, p.offset) = (chunk, offset + start as u64 * 4);
                }
            }
            if cfg!(not(feature = "diagnostics"))
                && starts.len() == 1
                && let Some(key) = last_own_cache_key
            {
                self.own_table_cache.insert(key, (starts[0].chunk, starts[0].offset, starts[0].len));
            }
        }
        // One chunk: converge lists that span multiple scratch chunks into a
        // single chunk, preferring the active slab or active scratch chunk so
        // tables already there are not copied onto themselves. Three rounds at
        // most, strictly monotonic across scratch chunks.
        let mut target = starts[0].chunk;
        let all_in_target = if starts.len() == 1 || starts.iter().all(|p| p.chunk == target) {
            true
        } else {
            let (slab_chunk, slab_rem, latest_chunk) = self.place_slab.active_for(list_id);
            let slab_viewed = slab_chunk != 0 && slab_rem > 0 && self.has_list_view(heap_key, slab_chunk);
            target = choose_target_chunk(starts, !words.is_empty(), slab_chunk, slab_rem, slab_viewed, latest_chunk);
            for _ in 0..3 {
                let away: usize = starts.iter().filter(|p| p.chunk != target).map(|p| p.len).sum();
                if away == 0 {
                    break;
                }
                // Never allocate backwards into an older slab chunk than `target`.
                if self.place_slab.list == list_id && self.place_slab.chunk != target {
                    self.place_slab.retire();
                }
                let (chunk, offset, to) = self.place(list, heap_key, host, PlaceRequest::Converge(away))?;
                let mut at = 0;
                for p in starts.iter_mut().filter(|p| p.chunk != target) {
                    {
                        let from: &[u32] = match p.source {
                            Source::Table(table) => &self.built_ref(compute, table).words,
                            Source::Own(start) => &words[start..start + p.len],
                        };
                        // SAFETY: room for `away` words at `to`, of the list's
                        // scratch memory, which nothing else writes; `at` and
                        // the list's length are within it.
                        unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.add(at), p.len) };
                    }
                    (p.chunk, p.offset) = (chunk, offset + at as u64 * 4);
                    if let Source::Table(table) = p.source {
                        let built = self.built_mut(compute, table);
                        (built.chunk, built.offset) = (p.chunk, p.offset);
                        crate::tablefill::add(crate::tablefill::N::Copied, 1);
                    }
                    at += p.len;
                }
                target = chunk;
            }
            starts.iter().all(|p| p.chunk == target)
        };
        // Diagnostics: the lists' slots that show a destroyed object
        // (`crate::shows`).
        #[cfg(feature = "diagnostics")]
        if crate::shows::stale_any() {
            for p in starts.iter() {
                let list_words: &[u32] = match p.source {
                    Source::Table(table) => &self.built_ref(compute, table).words,
                    Source::Own(start) => &words[start..start + p.len],
                };
                crate::shows::listed(list_words, |slot| host.cpu(slot).ptr, || program_of(self.pipeline, t));
            }
        }
        let view = if all_in_target && target != 0 && self.last_list_view.0 == heap_key && self.last_list_view.1 == target {
            self.last_list_view.2
        } else {
            match self.list_views.get(&(heap_key, target)) {
                Some(&view) if all_in_target => {
                    self.last_list_view = (heap_key, target, view);
                    view
                }
                _ => {
                    once!("draw: dropped, a stage's table lists could not be put in one scratch chunk");
                    return None;
                }
            }
        };
        if !lone {
            made.extend(starts.iter().map(|p| (p.slot, (p.offset * 8) as u32)));
        }
        Some(host.gpu_handle(view))
    }

    /// Makes `built` the list of the view table at `table`, descriptor
    /// `first` of `heap`, as `described` lays it out, for a bind by a stage
    /// that reads the entries `reads`, under the counts `now` ([`Built`]).
    /// Where the list does not stand it is built: every entry's slot taken,
    /// the memory of those the stage reads made readable, but for the
    /// entries carried from the list of the fill before ([`Built`]), whose
    /// owed work is then done as a standing list's (and theirs alone: the
    /// build did the work of the entries it found). Where it
    /// stands, a staged slot that may have moved has every entry taken
    /// again, and a count moved leaves owed the work of the entries whose
    /// work lasted until it ([`Lasts`]); then, if any entry is owed, the
    /// work owed by the entries the stage reads is done, and nothing else
    /// is read. None (and the list not made) if the description gives no
    /// layout, an entry needs a single slot and none is free, a required
    /// upload was refused, or there is no scratch memory.
    #[allow(clippy::too_many_arguments)]
    fn stand(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: bool,
        (table, first, described): (u64, u32, Described),
        now: Counts,
        reads: Reads<'_>,
        built: &mut Built,
        snapshot: &mut TableSnapshot,
        halves: &[u32],
    ) -> Option<()> {
        use crate::tablefill::{self, N};
        let in_heap = entries_in(heap, table);
        let read = |k: u32| table_record(table, in_heap, k);
        // The unlocked fast-path count could have changed while waiting
        // for the last rewrite. Pair the count with the records under the
        // same guard. A later rewrite invalidates this list at its next bind.
        let (guard, writes) = match described {
            Described::Persistent(i) => (crate::list::table_reading(i), tablefill::writes(i)),
            _ => (None, 0),
        };
        let stands = built.made
            && built.part == self.part
            && built.list == list.id()
            && built.live == self.live.serial()
            && built.heap == heap_key
            && built.writes == writes;
        let prior = !stands && std::mem::take(&mut built.prior);
        let count = if stands {
            built.count
        } else {
            built.made = false;
            if prior {
                std::mem::swap(&mut built.entries, &mut built.before);
                std::mem::swap(&mut built.bytes, &mut built.before_bytes);
            }
            built.entries.clear();
            built.bytes.clear();
            tablefill::entries(described, &mut built.entries)?
        };
        let persistent = matches!(described, Described::Persistent(_));
        if persistent {
            let all = !stands || built.counts.moved != now.moved || cfg!(feature = "diagnostics");
            snapshot.capture(built, all, built.counts.dirty_mask(now), reads, halves, read);
        }
        // No driver calls, staging, residency waits or scratch uploads under
        // the rewrite lock. Live still protects the staged slots we resolve.
        drop(guard);
        let captured = persistent.then_some(snapshot.entries.as_slice());
        // tablefill::entries filters out every index >= count. Use the new
        // layout's count here, since built.count can still describe a prior fill.
        let all_in_heap = count <= in_heap;
        let title = |k: u32| (all_in_heap || k < in_heap).then_some(first + k);
        let record_at = |i: usize, k: u32| {
            debug_assert!(k < count);
            if all_in_heap && captured.is_none() {
                crate::descriptor::record_words(table + u64::from(k) * 32)
            } else {
                bind_record(captured, table, in_heap, i, k)
            }
        };
        if !stands {
            // Built from the list of the fill before at this root slot
            // ([`Built`]), where that list would stand now but for the new
            // fill: it stood when this fill was bound, in the same part of
            // the title's list, host list, live serial and view heap, with
            // no staged slot moved since its words were taken, and the
            // layout is the same one and, read now, names the same entries.
            let layout = match described {
                Described::Transient(layout) => layout,
                _ => 0,
            };
            let from_before = prior
                && layout != 0
                && built.layout == layout
                && built.part == self.part
                && built.list == list.id()
                && built.live == self.live.serial()
                && built.heap == heap_key
                && built.counts.moved == now.moved;
            const SHAPE: u32 = tablefill::INDEX | 3 << tablefill::CLASS_SHIFT;
            let from_before = from_before
                && count == built.count
                && built.entries.len() == built.before.len()
                && built.entries.iter().zip(&built.before).all(|(e, old)| (e ^ old) & SHAPE == 0);
            if !from_before {
                built.words.clear();
                built.words.resize(count.max(1) as usize, host.title_null());
                built.at.clear();
                built.at.resize(built.words.len(), 0);
                built.prepare_snapshots(layout);
            }
            // What lasted until a count that moved is owed again by a
            // carried entry, as by a standing list's below.
            let dirty_mask = if from_before { built.counts.dirty_mask(now) & built.lasts_mask } else { 0 };
            // A standing read can clear a shared slot bit while another
            // entry still owes work. Rebuild the bits in the existing pass.
            built.reset_owing();
            // Whether a word is another than the list before had there (the
            // draws recorded before read that list where it lies).
            let mut changed = !from_before;
            let (mut carried, mut next_bytes) = (0u64, 0);
            let mut lasts_mask = 0u8;
            built.found.clear();
            for i in 0..built.entries.len() {
                let e = built.entries[i];
                let k = e & tablefill::INDEX;
                let title = title(k);
                let record = record_at(i, k);
                // The entry of the list before, if its word was found from
                // this very record; and whether its word names bytes by
                // their place (the slots of those are in the entries' order).
                let before = (from_before && built.records[i] == record && record != [0; 4]).then(|| built.before[i]);
                let was_bytes = from_before && built.before_bytes.get(next_bytes) == Some(&k);
                next_bytes += usize::from(was_bytes);
                // Carried: a staged view's slot or the null slot, bytes'
                // place, the place of constants the card reads in place.
                let carries = |old: u32| match Own::of(old) {
                    Own::None => true,
                    Own::Place => was_bytes || built.words[k as usize] & larp_shader::emit::CONSTANTS_IN_HEAP != 0,
                    Own::View | Own::Refused | Own::Deferred => false,
                };
                let kept = match before {
                    Some(old) if carries(old) => {
                        #[cfg(feature = "diagnostics")]
                        {
                            let handle = table + u64::from(k) * 32;
                            self.carry_checked(list, title, host, heap_key, staged_here, handle, old, built.words[k as usize], was_bytes);
                        }
                        built.carry_entry(i, k, old, dirty_mask, &mut lasts_mask);
                        if was_bytes {
                            built.bytes.push(k);
                        }
                        carried += 1;
                        continue;
                    }
                    // A single slot of the list's own with a view of the
                    // record: taken again for the same record, as at a walk
                    // again. (A constant view's bytes are taken anew.)
                    Some(old) if Own::of(old) != Own::Place => Some((Own::of(old), built.words[k as usize])),
                    _ => None,
                };
                if from_before {
                    built.mark_found(k);
                }
                let decoded = crate::descriptor::record_from_words(record);
                let staged = match decoded.as_ref() {
                    Some(crate::descriptor::DecodedRecord::Staged(record)) => Some(record),
                    _ => None,
                };
                let entry = match bytes_word_from_record(list, host, &mut self.fed_held, staged) {
                    Some(word) => {
                        built.bytes.push(k);
                        // A rebuilt bytes entry may have a different 32-byte
                        // record (format/stride) at the same fed-heap span;
                        // force a fresh placement so `own_table_cache` stays
                        // coherent with its record.
                        if from_before {
                            changed = true;
                        }
                        Entry { word, owed: false, lasts: Lasts::List, own: Own::Place }
                    }
                    None => self.list_entry(list, title, host, heap_key, staged_here, entry_kind(e), reads.has(k), kept, decoded)?,
                };
                changed |= built.write_entry(i, layout, record, &entry);
                built.note_owed(k, entry.owed, entry.lasts, &mut lasts_mask);
            }
            built.lasts_mask = lasts_mask;
            built.refresh_shifts(host);
            if changed {
                (built.chunk, built.offset) = self.put(list, heap_key, host, &built.words)?;
            }
            (built.part, built.list, built.live, built.heap, built.writes) =
                (self.part, list.id(), self.live.serial(), heap_key, writes);
            (built.counts, built.count, built.layout, built.made) = (now, count, layout, true);
            tablefill::add(if matches!(described, Described::Persistent(_)) { N::BuiltPersistent } else { N::BuiltTransient }, 1);
            tablefill::add(N::Entries, built.entries.len() as u64);
            tablefill::add(N::Bytes, built.bytes.len() as u64);
            if !from_before {
                return Some(());
            }
            tablefill::add(N::Carries, 1);
            tablefill::add(N::Carried, carried);
            tablefill::add(N::CarriesInPlace, u64::from(!changed));
            // (The work owed by the carried entries this stage reads: below,
            // as a standing list's; not that of the entries found anew,
            // whose work this build did.)
        }
        if built.counts.moved != now.moved {
            // Taken again by the function that built it: a word that changed
            // (a staged view's slot moved) is written with the rest anew, as
            // the draws recorded before read the list where it lies.
            tablefill::add(N::Retaken, 1);
            let mut changed = false;
            built.reset_owing();
            let mut lasts_mask = 0u8;
            let mut next_bytes = 0usize;
            for (i, e) in built.entries.iter_mut().enumerate() {
                let k = *e & tablefill::INDEX;
                // (Bytes named by their place lie there for the run; their
                // slots are stored in `entries` order.)
                if built.bytes.get(next_bytes) == Some(&k) {
                    next_bytes += 1;
                    lasts_mask |= 1u8 << (Lasts::of(*e) as u8);
                    if *e & OWED != 0 {
                        built.owing[k as usize / 64] |= 1 << (k % 64);
                        built.owed += 1;
                    }
                    continue;
                }
                let word = &mut built.words[k as usize];
                let kept = match Own::of(*e) {
                    Own::None => None,
                    own => Some((own, *word)),
                };
                let decoded = crate::descriptor::record_from_words(record_at(i, k));
                let entry = self.list_entry(list, title(k), host, heap_key, staged_here, entry_kind(*e), reads.has(k), kept, decoded)?;
                changed |= entry.word != *word;
                *word = entry.word;
                *e = walked(*e, &entry);
                lasts_mask |= 1u8 << (entry.lasts as u8);
                if entry.owed {
                    built.owing[k as usize / 64] |= 1 << (k % 64);
                    built.owed += 1;
                }
            }
            built.lasts_mask = lasts_mask;
            built.refresh_shifts(host);
            if changed {
                (built.chunk, built.offset) = self.put(list, heap_key, host, &built.words)?;
            }
            built.counts = now;
            return Some(());
        }
        if built.counts != now {
            // What lasted until a count that moved is owed again: bits
            // emptied, a write lock on a buffer object opened.
            let buf_emptied = built.counts.buffers != now.buffers;
            let tex_emptied = built.counts.textures != now.textures;
            let opened = built.counts.objects != now.objects;
            if buf_emptied || tex_emptied {
                tablefill::add(N::Emptied, 1);
            }
            if opened {
                tablefill::add(N::Opened, 1);
            }
            let dirty_mask = built.counts.dirty_mask(now);
            if built.lasts_mask & dirty_mask != 0 {
                built.mark_dirty_owed(dirty_mask);
            }
            built.counts = now;
        }
        // Nothing owed by any entry: nothing to read.
        if built.owed == 0 {
            built.found.clear();
            if stands {
                tablefill::add(N::Found, 1);
                tablefill::add(N::Skipped, 1);
            }
            return Some(());
        }
        // The work owed by the entries this stage reads: those it names,
        // then those the bind selects beside them.
        let mut worked = 0;
        let mut changed = false;
        let mut work = |state: &mut Self, built: &mut Built, k: u32| {
            let i = usize::from(built.at[k as usize]) - 1;
            let e = built.entries[i];
            worked += 1;
            let decoded = crate::descriptor::record_from_words(record_at(i, k));
            if Own::of(e) == Own::Deferred {
                // This entry still needs its descriptor. Reuse the other
                // entries even if no single slots remain for a full rebuild.
                let entry = state.list_entry(list, title(k), host, heap_key, staged_here, entry_kind(e), true, None, decoded)?;
                changed |= built.resolve_deferred(i, k, &entry);
            } else if let Some(lasts) = state.read_entry(list, built.words[k as usize], decoded, entry_kind(e)).ok()? {
                built.entries[i] = e & !(OWED | 3 << LASTS_SHIFT) | (lasts as u32) << LASTS_SHIFT;
                built.lasts_mask |= 1u8 << (lasts as u8);
                built.owed -= 1;
                built.owing[k as usize / 64] &= !(1 << (k % 64));
            }
            Some(())
        };
        let has_found = !built.found.is_empty();
        if !has_found {
            for at in 0..built.owing.len().min(reads.bits.len()) {
                let mut both = built.owing[at] & reads.bits[at];
                while both != 0 {
                    work(self, built, at as u32 * 64 + both.trailing_zeros())?;
                    both &= both - 1;
                }
            }
            for &k in reads.picks {
                if !reads.names(k) && built.owes(k) {
                    work(self, built, k)?;
                }
            }
        } else {
            for at in 0..built.owing.len().min(reads.bits.len()) {
                let mut both = built.owing[at] & reads.bits[at] & !built.found.get(at).copied().unwrap_or(0);
                while both != 0 {
                    work(self, built, at as u32 * 64 + both.trailing_zeros())?;
                    both &= both - 1;
                }
            }
            for &k in reads.picks {
                if !reads.names(k) && built.owes(k) && !built.found.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0) {
                    work(self, built, k)?;
                }
            }
            built.found.clear();
        }
        if changed {
            built.refresh_shifts(host);
            // Earlier recorded draws must keep the old list of words.
            (built.chunk, built.offset) = self.put(list, heap_key, host, &built.words)?;
        }
        if !stands {
            // (A list just built: not a bind of a standing list.)
        } else if worked == 0 {
            tablefill::add(N::Found, 1);
        } else {
            tablefill::add(N::Worked, 1);
            tablefill::add(N::WorkedEntries, worked);
        }
        Some(())
    }

    /// Diagnostics builds: the word a build finds
    /// for the record at `handle`, against `word`, which the list carries
    /// for it from the list before as entry `old`. Found as a build finds it
    /// for a stage that does not read the entry (a view not staged yet is
    /// made, nothing is made readable). The first differences are said.
    #[cfg(feature = "diagnostics")]
    #[allow(clippy::too_many_arguments)]
    fn carry_checked(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        handle: u64,
        old: u32,
        word: u32,
        was_bytes: bool,
    ) {
        use crate::tablefill::{self, N};
        let found = if was_bytes {
            bytes_word(list, host, handle)
        } else {
            let decoded = title.and_then(|_| crate::descriptor::record_from_words(crate::descriptor::record_words(handle)));
            self.list_entry(list, title, host, heap_key, staged_here, entry_kind(old), false, None, decoded)
                .filter(|e| e.own == Own::of(old))
                .map(|e| e.word)
        };
        tablefill::add(N::CarryCompared, 1);
        if found == Some(word) {
            return;
        }
        // A slot of a set of views of per-frame memory that ended (a new
        // frame began, or the set was full): a build makes the view again
        // in the thread's new set, and the list's word shows the same view
        // until the list ends (`stage::moved`), as a standing list's does.
        let record = crate::descriptor::staged_record(handle);
        if !was_bytes && Own::of(old) == Own::None && crate::descriptor::stage::of_ended_set(word) {
            tablefill::add(N::CarrySetEnded, 1);
            return;
        }
        tablefill::add(N::CarryDifferent, 1);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                word = format_args!("{word:#x}"),
                found = ?found.map(|w| format!("{w:#x}")),
                was_bytes,
                own = Own::of(old) as u32,
                record = ?record.map(|r| format!("i {:#x} generation {:#x} carried {:x?}", r.i, r.generation, r.carried)),
                quick = ?record.as_ref().and_then(crate::descriptor::stage::quick).map(|q| format!("{:#x} carried {}", q.index, q.carried)),
                "table lists: a list carries for a record another word than a build finds (the first 8 are said)"
            );
        }
    }

    /// The memory of a list's entry made readable for a stage that reads
    /// it, at a bind after the one that took its slot: `word` is the list's
    /// word for the captured record, an entry its layout names as `kind`,
    /// and stands ([`Built`]). Whether nothing is owed at its next read, and
    /// for how long: the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer. The view is the one
    /// the record names, found with nothing taken or made: a staged view at
    /// the slot the record gives with one load (`stage::quick`), else the
    /// record's own view.
    fn read_entry(
        &mut self,
        list: &HostList,
        word: u32,
        record: Option<DecodedRecord>,
        kind: ResourceType,
    ) -> Lookup<Lasts> {
        use crate::descriptor::stage;
        if let Some(DecodedRecord::Staged(r)) = record
            && let Some(q) = stage::quick(&r)
            && q.index == word
            && let Some(n) = stage::numbered(word)
        {
            if self.seen.named.test(n)
                && let Some(lasts) = self.seen.ready(list, n, kind, q.texture)
            {
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, &r, !q.texture);
                count_view(Sight::Repeat);
                return Ok(Some(lasts));
            }
            if let Some(taken) = stage::find(&r, &self.live)
                && taken.index() == word
            {
                return Ok(match readable(list, kind, taken.view(), Some(&taken))? {
                    Some(steady) if self.seen.named.test(n) => {
                        self.seen.made_ready(list, n, steady);
                        Some(steady.lasts())
                    }
                    _ => None,
                });
            }
        }
        Ok(match decoded_view(record) {
            Some(View::Constant(..)) | None => Some(Lasts::List),
            Some(view) => readable(list, kind, &view, None)?.map(Steady::lasts),
        })
    }

    /// The list at `at` (a root slot's of graphics or of compute, or a
    /// persistent table's), made empty where there is none yet.
    #[inline]
    fn built_mut(&mut self, compute: bool, at: At) -> &mut Box<Built> {
        match at {
            At::Slot(slot) => {
                let at = &mut self.table_slots[usize::from(compute)][usize::from(slot)];
                at.used = true;
                &mut at.built
            }
            At::Persistent(i) => {
                let idx = i as usize;
                if idx < PERSISTENT_FAST {
                    if self.persistent_fast.len() <= idx {
                        self.persistent_fast.resize_with(idx + 1, || None);
                    }
                    let pool = &mut self.built_pool;
                    self.persistent_fast[idx].get_or_insert_with(|| pool.take())
                } else {
                    let pool = &mut self.built_pool;
                    self.persistent.entry(i).or_insert_with(|| pool.take())
                }
            }
        }
    }

    /// The list at `at`, which [`State::built_mut`] has made.
    #[inline]
    fn built_ref(&self, compute: bool, at: At) -> &Built {
        match at {
            At::Slot(slot) => &self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => {
                let idx = i as usize;
                if idx < PERSISTENT_FAST {
                    self.persistent_fast[idx].as_deref().expect("built_mut created persistent_fast slot")
                } else {
                    &self.persistent[&i]
                }
            }
        }
    }

    #[inline]
    fn has_list_view(&mut self, heap_key: usize, chunk: usize) -> bool {
        if chunk == 0 {
            return false;
        }
        if self.last_list_view.0 == heap_key && self.last_list_view.1 == chunk {
            return true;
        }
        if let Some(&view) = self.list_views.get(&(heap_key, chunk)) {
            self.last_list_view = (heap_key, chunk, view);
            return true;
        }
        false
    }

    /// Room for `n` words of lists in `list`'s scratch memory: the chunk
    /// they lie in (its buffer, as a number), their byte offset there and
    /// their CPU address. The chunk's raw view, what a stage reads its
    /// lists through (`t<SLOT_TABLES>`), is made at a single slot of the
    /// list's own when a list first lies in the chunk. None without scratch
    /// memory or a free slot.
    fn place(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        request: PlaceRequest,
    ) -> Option<(usize, u64, *mut u32)> {
        let mut slab = self.place_slab;
        let mut out_of_scratch = false;
        let result = slab.place_with(
            list.id(),
            request,
            |words| {
                // (The chunk's buffer is lent for this call, not counted: the list
                // holds the chunk until its reset, `HostList::scratch_words`.)
                let Some((buffer, offset, _, to)) = list.scratch_words(words) else {
                    out_of_scratch = true;
                    return None;
                };
                out_of_scratch = false;
                let chunk = buffer.as_raw() as usize;
                Some((buffer, chunk, offset, to.cast()))
            },
            |chunk, buffer| {
                if self.has_list_view(heap_key, chunk) {
                    return Some(());
                }
                let buffer: &ID3D12Resource = buffer?;
                let view = self.single(heap_key, host)?;
                // SAFETY: a live buffer.
                let width = unsafe { buffer.GetDesc() }.Width;
                host.raw_at(view, buffer, 0, width);
                self.list_views.insert((heap_key, chunk), view);
                self.last_list_view = (heap_key, chunk, view);
                Some(())
            },
        );
        self.place_slab = slab;
        if result.is_none() && out_of_scratch {
            once!("draw: dropped, no scratch memory for a stage's table lists");
        }
        result
    }

    /// `words` written into `list`'s scratch memory ([`State::place`]):
    /// their chunk and byte offset.
    fn put(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        words: &[u32],
    ) -> Option<(usize, u64)> {
        let (chunk, offset, to) = self.place(list, heap_key, host, PlaceRequest::Table(words.len()))?;
        // SAFETY: room for these words of the list's scratch memory, which
        // nothing else writes.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), to, words.len()) };
        Some((chunk, offset))
    }

    /// The word a table's list holds for the captured record, an entry
    /// its layout names as `kind`: the host view slot of its staged view; a
    /// single slot of the list's own for a view not staged here; the null
    /// slot for no view. For a constant view, where its constants lie: their
    /// offset in the heap view, or a single slot of the list's own made a
    /// raw view of them ([`table_constants`]). `read`: the binding stage
    /// reads the entry, and the view's memory is made readable for `kind`.
    /// The entry says whether that work is owed at its next read by a
    /// stage: unless the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer for a view at a slot
    /// of the list's own; and how long the work done stands ([`Lasts`]). A
    /// constant view's place owes nothing while the list stands: its bytes
    /// were asked for when it was made. None if a single slot is needed and
    /// none is free. `title`: the index of the record's descriptor in its
    /// heap, none past the heap's end (the caller's [`entries_in`]).
    ///
    /// `kept`: at a walk again of a list, the entry's word as built when it
    /// is the list's own ([`Own`]): taken again where the record still asks
    /// for that kind of word, with its view's memory made readable again and
    /// nothing made.
    ///
    /// A staged slot the list named already whose view the list made
    /// readable with nothing left to do ([`Seen`]) is named with no more
    /// work: its record's slot is found with one load
    /// (`crate::descriptor::stage::quick`). Otherwise the view is taken
    /// (found, or made now; nothing is held for it, [`State::live`]) and
    /// made readable.
    #[allow(clippy::too_many_arguments)]
    fn list_entry(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
        decoded: Option<DecodedRecord>,
    ) -> Option<Entry> {
        use crate::descriptor::stage::{self, Found, Got};
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let count = |_what: usize| {
            #[cfg(feature = "diagnostics")]
            drawstat::add(_what, 1);
        };
        #[cfg(feature = "diagnostics")]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind) =
            (drawstat::LIST_STAGED, drawstat::LIST_CONSTANT, drawstat::LIST_SINGLE, drawstat::LIST_NULL, drawstat::LIST_ELSEWHERE);
        #[cfg(feature = "diagnostics")]
        let constant_made_kind = drawstat::CONSTANTS_MADE;
        #[cfg(not(feature = "diagnostics"))]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind, constant_made_kind) = (0, 0, 0, 0, 0, 0);
        // The word kept for the entry, if it was of this kind.
        let kept_as = |own: Own| kept.and_then(|(was, word)| (was == own).then_some(word));
        // Diagnostics: an entry the layout names as constants whose record
        // is another view's (the stage reads that view's slot as a raw view
        // of constants).
        let as_constants = || {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
        };
        if title.is_none() {
            count(null_kind);
            return Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None });
        }
        if let Some(entry) = Entry::keep_deferred(read, kept) {
            return Some(entry);
        }
        let record = match decoded {
            Some(DecodedRecord::Staged(r)) => Some(r),
            _ => None,
        };
        // Named by the list already, with nothing left to make readable (or
        // nothing to make readable now: the stage does not read it).
        if staged_here
            && let Some(r) = &record
            && let Some(q) = stage::quick(r)
            && let Some(n) = stage::numbered(q.index)
            && self.seen.named.test(n)
        {
            let ready = self.seen.ready(list, n, kind, q.texture);
            if ready.is_some() || !read {
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, r, read && !q.texture);
                count_view(if q.carried { Sight::Carried } else { Sight::Table });
                count_view(Sight::Repeat);
                count(staged_kind);
                as_constants();
                let lasts = ready.unwrap_or(if q.texture { Lasts::Textures } else { Lasts::Buffers });
                return Some(Entry { word: q.index, owed: ready.is_none(), lasts, own: Own::None });
            }
        }
        // What follows a view's slot: its memory made readable if the stage
        // reads the entry.
        let after = |view: &View, staged: Option<&stage::Taken>| {
            if read { readable(list, kind, view, staged) } else { Ok(None) }
        };
        // A buffer view the stage reads left null: counted by why for the
        // stage's program (`crate::nullviews`).
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        let null_read = |_view: &View| {
            #[cfg(feature = "diagnostics")]
            if read {
                crate::nullviews::note(crate::nullviews::buffer_why(crate::nullviews::last()), 0, 0, _view);
            }
        };
        let view = match record {
            Some(r) if staged_here => match stage::take(&r, &self.live) {
                Got::Staged(taken) => {
                    // What its making noted (a structured view read raw).
                    #[cfg(feature = "diagnostics")]
                    let why = taken.why();
                    #[cfg(not(feature = "diagnostics"))]
                    let why = 0;
                    #[cfg(feature = "diagnostics")]
                    if read {
                        crate::nullviews::note(crate::nullviews::buffer_why(why), 0, 0, taken.view());
                    }
                    let index = taken.index();
                    let n = stage::numbered(index);
                    count_view(match (taken.made, taken.found) {
                        (true, _) => Sight::Made,
                        (false, Found::Table) => Sight::Table,
                        (false, Found::Carried) => Sight::Carried,
                        (false, Found::Fallback) => Sight::Fallback,
                    });
                    match n {
                        Some(n) if self.seen.named.test(n) => count_view(Sight::Repeat),
                        _ => {
                            count_view(Sight::First);
                            if let Some(n) = n {
                                self.seen.named.set(n);
                            }
                        }
                    }
                    let texture = taken.is_texture();
                    debug_assert_eq!(texture, crate::descriptor::host::is_texture_view(taken.view()));
                    // (A view whose making noted something is made
                    // readable at every use: the note is counted so.)
                    let mut ready = n.and_then(|n| self.seen.ready(list, n, kind, texture));
                    if ready.is_none()
                        && let Some(steady) = after(taken.view(), Some(&taken)).ok()?
                        && let Some(n) = n
                        && why == 0
                    {
                        self.seen.made_ready(list, n, steady);
                        ready = self.seen.ready(list, n, kind, texture);
                    }
                    count(staged_kind);
                    as_constants();
                    let lasts = ready.unwrap_or(if texture { Lasts::Textures } else { Lasts::Buffers });
                    return Some(Entry { word: index, owed: ready.is_none(), lasts, own: Own::None });
                }
                Got::Direct(view) | Got::Other(view) => Some(view),
                Got::Refused(view) => {
                    null_read(&view);
                    let index = match kept_as(Own::Refused) {
                        Some(index) => index,
                        None => {
                            let index = self.single(heap_key, host)?;
                            host.make_null_for(index, &view);
                            index
                        }
                    };
                    let steady = after(&view, None).ok()?;
                    count(single_kind);
                    as_constants();
                    return Some(Entry { word: index, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::Refused });
                }
                Got::Unavailable => return Entry::unavailable(read, host.title_null()),
                Got::Gone => None,
            },
            _ => {
                let view = decoded_view(decoded);
                if record.is_some() && view.as_ref().is_some_and(|v| !matches!(v, View::Constant(..))) {
                    count(elsewhere_kind);
                }
                view
            }
        };
        let constants = |word: u32| Some(Entry { word, owed: false, lasts: Lasts::List, own: Own::Place });
        // A constant view's place, kept: its bytes were asked for when it was
        // made.
        if matches!(view, Some(View::Constant(..)))
            && let Some(word) = kept_as(Own::Place)
        {
            count(constant_kind);
            return constants(word);
        }
        match view {
            // The null constant view (no address, or no bytes): the
            // console's view of no bytes reads zeros, so does the raw view
            // the shader reads it through. (A raw view of its scratch would
            // hold no fewer than four bytes, which no fill writes.)
            Some(View::Constant(address, size)) if address == 0 || size == 0 => {
                let index = self.null_constants(heap_key, host)?;
                count(constant_kind);
                #[cfg(feature = "diagnostics")]
                drawstat::add(drawstat::CONSTANTS_NULL, 1);
                constants(index)
            }
            // A constant view: where its constants lie, for the shader's
            // raw loads (`larp_shader::emit::SLOT_TABLES`).
            Some(View::Constant(address, size)) => match table_constants(list, host, &mut self.memo, &mut self.fed_held, address, size) {
                Err(UploadUnavailable) => Entry::unavailable(read, host.title_null()),
                Ok(Some(Constants::InHeap(units))) => {
                    count(constant_kind);
                    // Diagnostics: the bytes kept for the compare once the
                    // list has run (`crate::constcheck`); and an entry the
                    // layout names as another kind of view, which reads the
                    // null slot for this dword.
                    #[cfg(feature = "diagnostics")]
                    {
                        list.heap_constants(address, size, self.pipeline);
                        drawstat::add(drawstat::CONSTANTS_OTHER_KIND, u64::from(kind != ResourceType::Cbv));
                    }
                    constants(larp_shader::emit::CONSTANTS_IN_HEAP | units)
                }
                Ok(Some(Constants::At(buffer, offset))) => {
                    let index = self.single(heap_key, host)?;
                    // (With the room a constant buffer view of them had:
                    // each source holds them on 256 bytes.)
                    host.raw_at(index, &buffer, offset, u64::from(size).next_multiple_of(256));
                    count(constant_kind);
                    count(constant_made_kind);
                    constants(index)
                }
                Ok(None) => {
                    count(null_kind);
                    Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None })
                }
            },
            Some(view) => {
                let index = match kept_as(Own::View) {
                    Some(index) => index,
                    None => match self.held_view(heap_key, host, &view) {
                        Ok(index) => index?,
                        Err(UploadUnavailable) => return Entry::unavailable(read, host.title_null()),
                    },
                };
                null_read(&view);
                let steady = after(&view, None).ok()?;
                count(single_kind);
                as_constants();
                Some(Entry { word: index, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::View })
            }
            None => {
                once!("table entry: one its layout names holds no view, it is given the null slot");
                count(null_kind);
                Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None })
            }
        }
    }

    /// A list's entry for the view named by `words`, made in a
    /// single slot of the stage's own list, for a stage whose program takes
    /// as a slot alone an entry named by its bytes' place ([`bytes_word`],
    /// `slot_views`); the view's
    /// memory made readable as `kind`, the layout's class of the entry. The
    /// null slot where the record names no view; None if no single slot is
    /// free.
    fn view_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        words: [u64; 4],
        kind: ResourceType,
    ) -> Option<u32> {
        let kind_tag = match kind {
            ResourceType::Srv => 0u8,
            ResourceType::Uav => 1,
            ResourceType::Cbv => 2,
            _ => 3,
        };
        let key = (heap_key, words, kind_tag);
        if let Some(&cached) = self.byte_views.get(&key) {
            return Some(cached);
        }
        let Some(view) = decoded_view(crate::descriptor::record_from_words(words)) else {
            return Some(host.title_null());
        };
        let index = self.held_view(heap_key, host, &view).ok()??;
        readable(list, kind, &view, None).ok()?;
        crate::tablefill::add(crate::tablefill::N::ByteViews, 1);
        self.byte_views.insert(key, index);
        Some(index)
    }

    /// A list's entry for `view`, at a place the shader moves halves
    /// through, shown as `twin`, its unsigned twin (`crate::halves`): a
    /// single slot of the stage's own list; the view's memory made readable
    /// as `kind`, the layout's class of the entry. None if no single slot is
    /// free.
    fn twin_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        view: &View,
        twin: &View,
        kind: ResourceType,
    ) -> Option<u32> {
        let index = self.held_view(heap_key, host, twin).ok()??;
        readable(list, kind, view, None).ok()?;
        crate::halves::add(crate::halves::N::Twins, 1);
        Some(index)
    }

    /// Diagnostics builds, at an entry of
    /// record `r` named with no more work as a staged slot: (`refreshed`: a
    /// buffer view made readable) the list has its refresh, or holds its
    /// copy whose card buffer is the layer's; of a buffer object's copy, if
    /// no write lock on an object opened since the bind's count ([`Seen`])
    /// and one on this object is open, the list noted its use under the open
    /// lock (the lock was open at the ask the slot's bit stands on).
    #[cfg(feature = "diagnostics")]
    fn repeat_checked(&self, list: &HostList, r: &crate::descriptor::Record, refreshed: bool) {
        use crate::descriptor::host::drawstat;
        drawstat::add(drawstat::REPEAT_COMPARED, 1);
        let Some(taken) = crate::descriptor::stage::find(r, &self.live) else {
            return;
        };
        let Some(((shadow, address, len), _, _)) = taken.answer().filter(|_| refreshed) else {
            return;
        };
        if !shadow.refresh_asked(list, address, len) {
            repeat_differs("a staged buffer view's refresh or its copy's hold", address, list.refresh_key().1);
        }
        if let Some(object) = shadow.object()
            && object.in_class()
            && self.seen.opened == crate::bufobj::opened()
            && object.lock_open()
            && !list.noted_open_use(object)
        {
            repeat_differs("a buffer object's use under an open write lock", address, self.seen.opened);
        }
    }

    /// The slot of the list's own, in the view heap `heap_key`, that reads
    /// zeros as a raw view: what a table's null constant view is read
    /// through. Made at the list's first such entry, held with its other
    /// dynamic slots; kept in `list_views` under no chunk.
    fn null_constants(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if let Some(&index) = self.list_views.get(&(heap_key, 0)) {
            return Some(index);
        }
        let index = self.single(heap_key, host)?;
        host.null_raw_at(index);
        self.list_views.insert((heap_key, 0), index);
        Some(index)
    }

    /// Ok(None) means no slot is free. An upload refusal leaves the
    /// unpublished slot available to the next entry in this same list.
    fn held_view(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap, view: &View) -> Lookup<u32> {
        let Some(index) = self.single(heap_key, host) else { return Ok(None) };
        self.finish_held_view(heap_key, index, host.make_held(index, view))?;
        Ok(Some(index))
    }

    /// Promoted and ordinary views publish their slot only on success.
    fn finish_held_view(
        &mut self,
        heap_key: usize,
        index: u32,
        made: Result<HeldView, UploadUnavailable>,
    ) -> Result<HeldViewKind, UploadUnavailable> {
        match made {
            Ok((resource, kind)) => {
                if let Some(resource) = resource {
                    self.held.push(HeldResource(resource));
                }
                Ok(kind)
            }
            Err(error) => {
                self.return_single(heap_key, index);
                Err(error)
            }
        }
    }

    /// Undo the immediately preceding single allocation if its view was never
    /// published. A single can also come from the tail of a bundle batch.
    #[cold]
    fn return_single(&mut self, heap_key: usize, index: u32) {
        for batch in [&mut self.singles, &mut self.bundle_slots] {
            if batch.heap == heap_key && batch.remaining.start == index + 1 {
                batch.remaining.start = index;
                return;
            }
        }
        debug_assert!(false, "unpublished slot did not come from either batch");
    }

    /// A retake or a carry can already have overwritten words, records
    /// and owed bits. Force a fresh build on failure, keeping vector room.
    #[inline]
    fn try_stand(&mut self, built: &mut Built, make: impl FnOnce(&mut Self, &mut Built) -> Option<()>) -> Option<()> {
        let result = self.try_table_slots(|state| make(state, built));
        if result.is_none() {
            built.made = false;
            built.prior = false;
        }
        result
    }

    /// A failed table may have taken several single slots before reaching
    /// the unavailable view. Restore only this unpublished group's slots.
    /// Earlier draws can still name every slot taken before this call.
    #[inline]
    fn try_table_slots(&mut self, make: impl FnOnce(&mut Self) -> Option<()>) -> Option<()> {
        let singles = self.singles.clone();
        let bundle_slots = self.bundle_slots.clone();
        let dynamic = self.dynamic.len();
        let held = self.held.len();
        let result = make(self);
        if result.is_none() {
            self.rollback_table_slots(singles, bundle_slots, dynamic, held);
        }
        result
    }

    #[cold]
    fn rollback_table_slots(&mut self, singles: SingleSlots, bundle_slots: SingleSlots, dynamic: usize, held: usize) {
        // Before the first refill, any new slots came from the unused
        // tail of the previous batch. Later batches belong wholly to us.
        let batches = &self.dynamic[dynamic..];
        let keep = |heap, index| {
            !(heap == singles.heap && singles.remaining.contains(&index))
                && !(heap == bundle_slots.heap && bundle_slots.remaining.contains(&index))
                && !batches.iter().any(|&(h, first, n)| h == heap && (first..first + n).contains(&index))
        };
        self.list_views.retain(|&(heap, _), index| keep(heap, *index));
        self.byte_views.retain(|&(heap, ..), index| keep(heap, *index));
        self.last_list_view = (0, 0, 0);
        self.singles = singles;
        self.bundle_slots = bundle_slots;
        self.held.truncate(held);
        for (heap, first, n) in self.dynamic.drain(dynamic..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }

    /// A single dynamic slot of the view heap `heap_key`
    /// for this list, taken [`SINGLES_AT_ONCE`] at a time and held with the
    /// list's other dynamic slots until its submission has run.
    fn single(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if let Some(index) = self.singles.take(heap_key) {
            return Some(index);
        }
        if let Some(index) = self.bundle_slots.run(heap_key, 1) {
            return Some(index);
        }
        let (first, n) = host.dynamic_batch(1, SINGLES_AT_ONCE)?;
        self.dynamic.push((heap_key, first, n));
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_SINGLES, u64::from(n));
        self.singles = SingleSlots { heap: heap_key, remaining: first + 1..first + n };
        Some(first)
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || (TRACED.load(Ordering::Relaxed) < 64 && TRACED.fetch_add(1, Ordering::Relaxed) < 64);
        if !logged && FRAME_LEN.load(Ordering::Acquire) == FRAME_LIMIT {
            return;
        }
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        if FRAME_LEN.load(Ordering::Acquire) == FRAME_LIMIT {
            return;
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < FRAME_LIMIT {
            frame.push(line);
            FRAME_LEN.store(frame.len(), Ordering::Release);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let prepared = self.prepare_for(list, false);
        let ready = prepared.is_some();
        // Zero-GS rectangle pipelines expand counts `3 -> 6` directly into a
        // triangle list without VB expansion; GS rectangle pipelines draw the
        // title's 3 vertices as they are; others fall back to CPU VB expansion.
        let rect_mode = prepared.unwrap_or(crate::pipeline::host::RectMode::None);
        let cpu_rects = ready && self.topology == RECTANGLES && rect_mode == crate::pipeline::host::RectMode::None;
        let expand_rects = self.topology == RECTANGLES && rect_mode == crate::pipeline::host::RectMode::ExpandTriangles;
        let ran = ready && (!cpu_rects || self.rectangles(list, vertices, first));
        #[cfg(feature = "diagnostics")]
        if ready && !ran {
            my_counter_shard().failed(PrepPath::Direct, PrepFailure::Geometry);
        }
        if cpu_rects {
            // (the expansion set vertex buffers of its own on the host list)
            self.input_vertex = None;
        }
        if ran {
            let (count, from) = if cpu_rects {
                (crate::indirect::expand_rect_vertices(vertices), 0)
            } else if expand_rects {
                (
                    crate::indirect::expand_rect_vertices(vertices),
                    crate::indirect::expand_rect_vertices(first),
                )
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("draw"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded =
                self.record_before(list, false, || format!("draw {count}x{instances} from {from} instance {first_instance}"));
            list.note_gpu_work();
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            inc_drawn();
        }
        self.queried(list, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// A title draw on `list`, recorded on the host if `ran`: the title's
    /// occlusion queries open there note it (`crate::query::drawn`), with
    /// the host pipeline's depth, stencil and blend state and the targets
    /// it drew into (diagnostics).
    pub(crate) fn queried(&self, list: &HostList, ran: bool) {
        if !list.queries().open() {
            return;
        }
        crate::query::drawn(list, ran, || match crate::pipeline::peek_host_pipeline(self.pipeline as This) {
            Some(p) if ran => format!(
                "{}; {} colour targets, depth target {}",
                if p.state.is_empty() { "no state" } else { &p.state },
                self.targets.len(),
                self.depth != 0
            ),
            _ => "not drawn".to_owned(),
        });
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let (start, end) = p.input_ranges[slot as usize];
            if start == end {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangles: vertices outside their buffer, not drawn");
                return false;
            }
            // Vertices in memory the GPU owns: title memory there holds
            // nothing (said once, counted).
            if crate::regions::touches_owned(from as usize, (rects * 3 * stride) as usize) {
                crate::regions::refused(crate::regions::Refused::Rects, from as usize, (rects * 3 * stride) as usize);
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            // A piece's address is not memory: its system copy is read
            // (`crate::pieces`).
            let address = from;
            let from = crate::pieces::readable(from, rects * 3 * stride, crate::pieces::Reader::Rects);
            // No live piece behind a piece's address: nothing to read.
            if crate::pieces::holds(from, 1) {
                once!(slot, "rectangles: vertices at a piece's address with no piece, not drawn");
                return false;
            }
            // A piece's system copy lies in the streaming allocator's arena,
            // whose blocks' pages are decommitted at their release
            // (`crate::pager`), which nothing orders with the submission
            // that reads them.
            let system_copy = from != address;
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            let inputs = p.inputs.clone();
            list.defer_host_read(from as *const u8, n * 3 * stride, move || {
                let elements = inputs[usize::from(start)..usize::from(end)].iter().map(|e| (e.offset, e.format));
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading(from, n * 3 * stride);
                // SAFETY: the scratch memory is the list's.
                let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride) };
                if system_copy {
                    // A piece's system copy may be gone by now: copied with
                    // a read that fails instead of faulting. Gone, the
                    // vertices are zeros: every vertex the same, triangles
                    // of no area, nothing drawn (but by a vertex shader
                    // that places vertices by `SV_VertexID`).
                    let mut src = vec![0u8; n * 3 * stride];
                    if crate::safecopy::copy_known(from as *const u8, src.as_mut_ptr(), src.len()) {
                        crate::primitive::expand_rects(&src, dst, stride, elements);
                    } else {
                        dst.fill(0);
                        crate::pieces::rects_gone();
                    }
                    return;
                }
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded).
                let src = unsafe { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) };
                crate::primitive::expand_rects(src, dst, stride, elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        let draw = resolve_indexed(self.topology, || {
            Self::direct_pipeline(self.pipeline as This, false).map(|p| (p, p.rects))
        });
        let prepared = match draw {
            IndexedDraw::Unavailable => None,
            IndexedDraw::Unsupported => {
                #[cfg(feature = "diagnostics")]
                my_counter_shard().failed(PrepPath::Direct, PrepFailure::Setup);
                once!("rectangles: indexed ones not drawn");
                None
            }
            // The initial peek may have missed a lazy pipeline which was
            // just made by direct_pipeline. Do not draw the whole rectangle
            // if the mask suppresses it and the quad variant is still cold.
            IndexedDraw::Ready { pipeline, .. }
                if self.quad_mask.is_some() && self.masked_out_with(pipeline) => return,
            IndexedDraw::Ready { pipeline, expand_rects } => self
                .prepare_with(
                    list,
                    pipeline,
                    !expand_rects,
                    #[cfg(feature = "diagnostics")]
                    PrepPath::Direct,
                )
                .then_some(expand_rects),
        };
        if let Some(expand_rects) = prepared {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("indexed"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || {
                format!("indexed {indices}x{instances} from {first} base {base} instance {first_instance}")
            });
            list.note_gpu_work();
            // SAFETY: an open list with everything set.
            unsafe {
                if expand_rects {
                    list.list.DrawInstanced(
                        crate::indirect::expand_rect_vertices(indices),
                        instances,
                        crate::indirect::expand_rect_vertices(first),
                        first_instance,
                    )
                } else {
                    list.list
                        .DrawIndexedInstanced(indices, instances, first, base, first_instance)
                }
            };
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            inc_drawn();
        }
        let ran = prepared.is_some();
        self.queried(list, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart in the validated title range, and an
    /// optional count. The GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        records: crate::indirect::Records,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        if crate::pipeline::is_skipped(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        // (done: nothing of it exists)
        if kind != DISPATCH && self.masked_out() {
            return true;
        }
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let setup_failed = |what: &str| {
            #[cfg(feature = "diagnostics")]
            my_counter_shard().failed(PrepPath::Indirect, PrepFailure::Setup);
            why(what);
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            {
                my_counter_shard().failed(PrepPath::Indirect, PrepFailure::Pipeline);
                crate::pipeline::note_drop(self.pipeline as This);
            }
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed either by a zero-GS vertex replacement
        // (`RectMode::ExpandTriangles`, where `indirect::expand_rect_draw`
        // scales `3 -> 6` vertices per rectangle) or by the pipeline's
        // geometry stage (`RectMode::GeometryShader`).
        let rect_mode = p.rects;
        let expand_rects = self.topology == RECTANGLES
            && rect_mode == crate::pipeline::host::RectMode::ExpandTriangles
            && matches!(kind, DRAW | INDEXED);
        let made_rects = rect_mode == crate::pipeline::host::RectMode::None
            && kind == DRAW
            && self.topology == RECTANGLES
            && p.inputs.is_empty();
        if made_rects {
            once!("rectangles: indirect ones without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES
                    || made_rects
                    || rect_mode != crate::pipeline::host::RectMode::None)
                    && !p.compute
                    && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            setup_failed(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let (arguments, len, count) = (records.address, records.bytes, records.counter);
        let Some(args) = self.memo.find(arguments, len, Asker::Indirect) else {
            setup_failed("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match self.memo.find(at, 4, Asker::Indirect) {
                Some(s) => Some((s, at)),
                None => {
                    setup_failed("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        // Keep the refresh, bounds checks, capture and dispatch on the same record.
        let water = if kind == DISPATCH && max == 1 && count.is_none() {
            self.water_arguments(p, &records, args.span())
        } else {
            None
        };
        let arguments = water.as_ref().map_or(arguments, |r| r.address);
        let offset = args.offset(arguments);
        if !crate::indirect::aligned_offsets(offset, counter.as_ref().map(|(s, at)| s.offset(*at))) {
            setup_failed("unaligned host argument or count offset");
            return false;
        }
        // A dispatch by a program that takes the number of its first group,
        // which may have more groups than the host runs in one dimension:
        // in parts if its program's record can pass that
        // (`crate::indirect::bounded` says no), else as the title made it.
        let based = if kind == DISPATCH && max == 1 && count.is_none() {
            p.group_base
        } else {
            None
        };
        let hash = based.and(p.stages.first()).map(|stage| stage.shader.hash.as_str());
        let exempt = hash.and_then(crate::indirect::bounded)
            .filter(|_| !water.is_some_and(|r| r.needs_split));
        let parts = based
            .filter(|_| exempt.is_none() && has_host_signature(DISPATCH, crate::indirect::PART_BYTES as u32));
        let (clamped, at, exec_kind, exec_stride) = {
            args.refresh(list, arguments, len, Ask::sized(Who::Indirect, len));
            if let Some((s, at)) = &counter {
                s.refresh(list, *at, 4, Ask::sized(Who::Indirect, 4));
            }
            let mut ran_compute = false;
            let resolved = if expand_rects {
                let list_id = list.id();
                let epoch = list.indirect_epoch();
                let cached = self.rect_indirect_cache.as_ref().filter(|c| {
                    c.list_id == list_id
                        && c.epoch == epoch
                        && c.kind == kind
                        && c.stride == stride
                        && c.max == max
                        && c.arguments == arguments
                        && c.count == count
                });
                if let Some(c) = cached {
                    Some((Some(c.buffer.clone()), c.offset, DRAW, c.dst_stride))
                } else {
                    let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                    match crate::indirect::expand_rect_draw(
                        list,
                        (&args.buffer, offset),
                        count_arg,
                        kind,
                        stride,
                        max,
                    ) {
                        Some((buf, off, dst_stride)) => {
                            if max > 0 {
                                ran_compute = true;
                            }
                            self.rect_indirect_cache = Some(RectIndirectCache {
                                list_id,
                                epoch,
                                kind,
                                stride,
                                max,
                                arguments,
                                count,
                                buffer: buf.clone(),
                                offset: off,
                                dst_stride,
                            });
                            Some((Some(buf), off, DRAW, dst_stride))
                        }
                        None => None,
                    }
                }
            } else if parts.is_some() {
                ran_compute = true;
                crate::indirect::bound_split(list, (&args.buffer, offset), hash.unwrap_or_default())
                    .map(|(b, o)| (Some(b), o, kind, stride))
            } else if kind == DISPATCH
                && max != 0
                && crate::indirect::guard_enabled()
                && p.stages.first().is_some_and(|s| crate::indirect::guarded(s.shader.hash.as_str()))
            {
                // Bound RT lighting records before ExecuteIndirect. Rebind the
                // original compute root and pipeline after the clamp pass.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                ran_compute = true;
                crate::indirect::bound_guarded(list, (&args.buffer, offset), stride, max, count_arg)
                    .map(|(b, o)| {
                        static LOGGED: std::sync::Once = std::sync::Once::new();
                        LOGGED.call_once(|| tracing::info!("RT lighting dispatch guard recorded (LARP_GUARD_RT_DISPATCH=1)"));
                        (Some(b), o, kind, stride)
                    })
            } else {
                Some((None, offset, kind, stride))
            };
            let Some((clamped, at, exec_kind, exec_stride)) = resolved else {
                setup_failed("not bounded (no clamp, or arguments not 4-byte aligned)");
                return false;
            };
            #[cfg(feature = "diagnostics")]
            note_based(exempt, parts.is_some().then_some(p));
            // Diagnostics: whether a record executed as made by its count's
            // bound asks more than the host runs.
            #[cfg(feature = "diagnostics")]
            let checked = exempt.is_some() && {
                let tag = p.stages.first().and_then(|s| u32::from_str_radix(s.shader.hash.get(..8)?, 16).ok());
                let bounded_ref = clamped.as_ref().unwrap_or(&args.buffer);
                crate::indirect::record_check(list, (bounded_ref, at), tag.unwrap_or(u32::MAX))
            };
            #[cfg(not(feature = "diagnostics"))]
            let checked = false;
            // (A clamp, rect expansion, or check bound its own compute pipeline and root.)
            if ran_compute || checked {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
            }
            (clamped, at, exec_kind, exec_stride)
        };
        let bounded = clamped.as_ref().unwrap_or(&args.buffer);
        if !matches!(exec_kind, DRAW | INDEXED | DISPATCH | MESH) {
            setup_failed("no host signature");
            return false;
        }
        let sig_kind = if parts.is_some() { DISPATCH } else { exec_kind };
        let sig_stride = if parts.is_some() { crate::indirect::PART_BYTES as u32 } else { exec_stride };
        if self.last_sig.2.is_none() || self.last_sig.0 != sig_kind || self.last_sig.1 != sig_stride {
            let Some(sig) = host_signature_cloned(sig_kind, sig_stride) else {
                setup_failed("no host signature");
                return false;
            };
            self.last_sig = (sig_kind, sig_stride, Some(CachedSig(sig)));
        }
        let ran = match exec_kind {
            DRAW | INDEXED | MESH => self.prepare_with(
                list,
                p,
                exec_kind == INDEXED,
                #[cfg(feature = "diagnostics")]
                PrepPath::Indirect,
            ),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            // Graphics failures were already counted inside prepare_with.
            #[cfg(feature = "diagnostics")]
            if exec_kind == DISPATCH {
                my_counter_shard().failed(PrepPath::Indirect, PrepFailure::Bind);
            }
            why("prepare failed");
            return false;
        }
        if exec_kind == DISPATCH {
            self.observe_rr_dispatch(p);
        }
        // Any dispatch/mesh or storing draw could modify indirect buffers read later.
        if matches!(kind, DISPATCH | MESH) || p.stages.iter().any(|s| s.translated().stores) {
            list.bump_indirect_epoch();
            self.rect_indirect_cache = None;
        }
        list.note_gpu_work();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("indirect"));
        #[cfg(feature = "diagnostics")]
        self.draw_bytes(
            list,
            Some(crate::capture::ByteView {
                label: "indirect arguments".to_owned(),
                address: arguments,
                len,
                note: format!("kind {kind}, {max} record(s) of {stride} bytes, as the execution reads them"),
                host: if clamped.is_some() {
                    Err("rewritten into the scratch buffer: not read".to_owned())
                } else {
                    Ok((bounded.clone(), at, format!("copy {} {}", args.id(), args.placement()), len))
                },
            }),
        );
        #[cfg(feature = "diagnostics")]
        let cells = if kind == DISPATCH { None } else { self.cells_before(list) };
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, kind == DISPATCH, || {
            format!("indirect kind {kind} max {max} stride {stride} at {arguments:#x}{}", if parts.is_some() { " in parts" } else { "" })
        });
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached on `self.last_sig`.
        let signature = &self.last_sig.2.as_ref().unwrap().0;
        if let Some((param, dword)) = parts {
            unsafe {
                for part in 0..crate::indirect::SPLIT {
                    list.list.SetComputeRoot32BitConstant(param, part * crate::indirect::PART, dword);
                    let at = at + u64::from(part) * crate::indirect::PART_BYTES;
                    list.list.ExecuteIndirect(signature, 1, bounded, at, None, 0);
                }
                list.list.SetComputeRoot32BitConstant(param, 0, dword);
            }
            self.sent.forget(true, param);
        } else {
            unsafe {
                list.list.ExecuteIndirect(
                    signature,
                    max,
                    bounded,
                    at,
                    counter.as_ref().map(|(s, _)| &s.buffer),
                    counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                )
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.cells_after(list, cells);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, kind == DISPATCH, Some(if parts.is_some() { None } else { Some((arguments, len)) }));
        if kind == DISPATCH {
            inc_dispatched();
        } else {
            inc_drawn();
        }
        true
    }
}

/// The thread groups that hold `threads` threads in each dimension of a
/// compute pipeline's program: each count divided by the console program's
/// group size, rounded up. The host starts every lane of the last group.
fn groups_of(p: &HostPipeline, threads: [u32; 3]) -> [u32; 3] {
    let Some(stage) = p.stages.first() else { return threads };
    let Some(group) = stage.translated().threads.filter(|g| !g.contains(&0)) else {
        once!(
            pipeline = %p.name,
            "dispatch: counted in threads, of a program without a thread-group size; the counts are dispatched as \
             groups"
        );
        return threads;
    };
    std::array::from_fn(|d| threads[d].div_ceil(group[d]))
}

/// Diagnostics: indirect dispatches of programs with a group base executed
/// as made, by [`crate::indirect::Bound`], and those split, by program.
#[cfg(feature = "diagnostics")]
static BASED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(feature = "diagnostics")]
#[repr(align(64))]
struct SplitCounts(std::sync::Mutex<Option<crate::host::FastMap<String, u64>>>);
#[cfg(feature = "diagnostics")]
static SPLIT_BY: [SplitCounts; crate::list::RECORDING_SHARDS] =
    [const { SplitCounts(std::sync::Mutex::new(None)) }; crate::list::RECORDING_SHARDS];

/// Diagnostics: an indirect dispatch of a program with a group base,
/// executed as made by its count's bound (`exempt`), or split (`split`,
/// its pipeline).
#[cfg(feature = "diagnostics")]
fn note_based(exempt: Option<crate::indirect::Bound>, split: Option<&crate::pipeline::host::HostPipeline>) {
    if let Some(b) = exempt {
        BASED[b as usize].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(p) = split {
        let hash = p.stages.first().map_or("?", |s| s.shader.hash.as_str());
        let mut by = SPLIT_BY[crate::list::recording_shard()].0.lock().unwrap_or_else(|e| e.into_inner());
        let by = by.get_or_insert_with(Default::default);
        match by.get_mut(hash) {
            Some(n) => *n += 1,
            None => {
                by.insert(hash.to_owned(), 1);
            }
        }
    }
}

/// The split lines (diagnostics): indirect dispatches of programs with a
/// group base, executed as made or in parts, and the check of those
/// executed as made, per frame.
#[cfg(feature = "diagnostics")]
fn split_report(frames: f64) {
    let [cpu, writer, screen, unread] = [0, 1, 2, 3].map(|i| BASED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let mut all = crate::host::FastMap::default();
    for shard in &SPLIT_BY {
        let by = shard.0.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        for (hash, n) in by {
            *all.entry(hash).or_default() += n;
        }
    }
    let mut by: Vec<(String, u64)> = all.into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let split = by.iter().map(|(_, n)| *n).sum::<u64>() as f64 / frames;
    let most: Vec<String> = by.iter().take(16).map(|(h, n)| format!("{h} {:.1}", *n as f64 / frames)).collect();
    tracing::debug!(
        "  indirect dispatches of programs that take their first group's number, per frame: {:.1} executed as the \
         title made them ({cpu:.1} bounded by the CPU's caps, {writer:.1} by their writer's groups, {screen:.1} by \
         the screen's tiles, {unread:.1} with no bound read and nothing read that passes the limit); {split:.1} \
         executed in {} parts through our clamp pass ({} programs), by program, most first: {}",
        cpu + writer + screen + unread,
        crate::indirect::SPLIT,
        by.len(),
        most.join(", "),
    );
    let asked = &crate::indirect::EXEMPT_ASKED;
    let [over, largest, tag] = [0, 1, 2].map(|i| asked[i].swap(0, Ordering::Relaxed));
    tracing::debug!(
        "  indirect records executed as made that asked more than 65,535 groups in a dimension (must be 0; a \
         program that does belongs in indirect.rs OVER): {:.1} per frame; the most groups in x one asked: \
         {largest}; a program one of them was of: {}",
        over as f64 / frames,
        if over == 0 { "none".to_owned() } else { format!("{tag:08x}") },
    );
}

type HostSignatures = Vec<((u32, u32), ID3D12CommandSignature)>;

// Each thread keeps the host command signatures it asked for: the global lock
// is taken only on a thread's first ask of a `(kind, stride)` pair.
thread_local! {
    static HOST_SIGNATURES: std::cell::RefCell<HostSignatures> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Ensures the host command signature for `(kind, stride)` exists in this
/// thread's cache without cloning its COM interface.
fn has_host_signature(kind: u32, stride: u32) -> bool {
    if HOST_SIGNATURES.with_borrow(|m| m.iter().any(|(k, _)| *k == (kind, stride))) {
        return true;
    }
    let Some(signature) = host_signature_made(kind, stride) else {
        return false;
    };
    HOST_SIGNATURES.with_borrow_mut(|m| m.push(((kind, stride), signature)));
    true
}

/// Returns a cloned host command signature for `(kind, stride)` from the
/// thread-local cache (creating once under the global lock on first sight).
fn host_signature_cloned(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    if !has_host_signature(kind, stride) {
        return None;
    }
    HOST_SIGNATURES.with_borrow(|m| m.iter().find(|(k, _)| *k == (kind, stride)).map(|(_, s)| s.clone()))
}

/// [`host_signature`], from the signatures every thread shares.
fn host_signature_made(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature: refused");
        return None;
    }
    let signature = signature?;
    #[cfg(feature = "diagnostics")]
    crate::passes::signature(&signature, kind);
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// For the table at `table`, the entries among the shader's half places
/// there (`halves`, their dwords, `HostShader::half_views`) whose view has
/// an unsigned twin (`crate::halves::twin`): (entry, view, twin). Each half
/// place's view is counted by its format (`crate::halves::looked`).
fn half_twins(
    heap: &crate::descriptor::Heap,
    live: &crate::descriptor::stage::Live,
    table: u64,
    halves: &[u32],
    snapshot: Option<&[[u64; 4]]>,
    twins: &mut Vec<(u32, View, View)>,
) {
    for (i, &dword) in halves.iter().enumerate() {
        let k = dword / 8;
        let handle = table + u64::from(k) * 32;
        // (An entry past the heap's end has no record: the list names the null slot.)
        let words = match snapshot {
            Some(records) => records[i],
            None if heap.index(handle).is_some() => crate::descriptor::record_words(handle),
            None => [0; 4],
        };
        let decoded = crate::descriptor::record_from_words(words);
        let view = if let Some(DecodedRecord::Staged(r)) = decoded
            && let Some(taken) = crate::descriptor::stage::find(&r, live)
        {
            Some(taken.view().clone())
        } else {
            decoded_view(decoded)
        };
        if let Some(twin) = crate::halves::looked(view.as_ref())
            && let Some(view) = view
            && !twins.iter().any(|w: &(u32, View, View)| w.0 == k)
        {
            twins.push((k, view, twin));
        }
    }
}

/// The kind a list's entry is made readable as: its class in the table's
/// layout ([`Built::entries`]).
fn entry_kind(entry: u32) -> ResourceType {
    match entry >> crate::tablefill::CLASS_SHIFT & 3 {
        crate::tablefill::SRV => ResourceType::Srv,
        crate::tablefill::UAV => ResourceType::Uav,
        _ => ResourceType::Cbv,
    }
}

/// The word of the table entry at `handle` if its record carries bytes of
/// the fed heap (`crate::descriptor::stage::carried_bytes`): their place in
/// the heap view (`larp_shader::emit::BYTES_IN_HEAP`), and the list's
/// read of them noted, as for a table's constants ([`table_constants`]):
/// they are complete before the list is closed, and its submission goes
/// behind their copies. No view is made and nothing is held; the word
/// stands while the list does. None for any other record, and for bytes the
/// heap view does not show on 16 bytes (or with no heap view): that entry
/// is a view like any other.
#[cfg(feature = "diagnostics")]
fn bytes_word(list: &HostList, host: &crate::descriptor::host::HostHeap, handle: u64) -> Option<u32> {
    let r = crate::descriptor::staged_record(handle)?;
    bytes_word_from_record(list, host, &mut (0, 0), Some(&r))
}

fn bytes_word_from_record(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    fed_held: &mut (u64, usize),
    record: Option<&crate::descriptor::Record>,
) -> Option<u32> {
    let r = record?;
    let (at, len) = crate::descriptor::stage::carried_bytes(r)?;
    let units = host.heap_view(at, len)?;
    let copy = crate::heapfeed::copy_holding(at, u64::from(len))?;
    hold_fed_once(fed_held, list, copy, at, u64::from(len), Who::TableSrv);
    Some(larp_shader::emit::BYTES_IN_HEAP | units)
}

/// A list's entry (its index and class) with what a walk found: what its
/// word is ([`Own`]), whether its work is owed again ([`OWED`]) and how long
/// the work done stands ([`Lasts`]).
fn walked(entry: u32, found: &Entry) -> u32 {
    entry & !(7 << OWN_SHIFT | OWED | 3 << LASTS_SHIFT)
        | (found.own as u32) << OWN_SHIFT
        | if found.owed { OWED } else { 0 }
        | (found.lasts as u32) << LASTS_SHIFT
}

impl Built {
    /// Where this stage can read the list without making a fresh copy.
    #[inline]
    fn placement(
        &self,
        slot: u8,
        at: At,
        reach: u32,
        needs_own: bool,
        cached_own: Option<(usize, u64, usize)>,
    ) -> Option<Placed> {
        let (chunk, offset, len) = match cached_own {
            Some(place) => place,
            None if !needs_own && reach as usize <= self.words.len() => (self.chunk, self.offset, self.words.len()),
            None => return None,
        };
        Some(Placed { slot, source: Source::Table(at), len, chunk, offset })
    }

    /// Reuse a standing list only when this stage needs no guarded records
    /// and none of the work it reads is owed. Its own views are made below
    /// just as for a list returned by stand().
    #[inline]
    fn reuse_standing(
        &mut self,
        now: Counts,
        reads: Reads<'_>,
        reach: u32,
        persistent: bool,
        halves: &[u32],
        cached_bytes: impl FnOnce(usize, u64) -> bool,
    ) -> bool {
        use crate::tablefill::{self, N};
        if self.counts.moved != now.moved
            || (persistent && !halves.is_empty())
            || reach as usize > self.words.len()
            || self.lasts_mask & self.counts.dirty_mask(now) != 0
            || !self.ready_for(reads)
            // Making new byte views reads snapshot.entries. For a persistent
            // table only an existing copy can skip the guarded capture.
            || (persistent && reads.needs_byte_views(&self.bytes) && !cached_bytes(self.chunk, self.offset))
        {
            return false;
        }
        if self.counts != now {
            if self.counts.buffers != now.buffers || self.counts.textures != now.textures {
                tablefill::add(N::Emptied, 1);
            }
            if self.counts.objects != now.objects {
                tablefill::add(N::Opened, 1);
            }
            self.counts = now;
        }
        tablefill::add(N::Found, 1);
        if self.owed == 0 {
            self.found.clear();
            tablefill::add(N::Skipped, 1);
        }
        true
    }

    #[inline]
    fn ready_for(&self, reads: Reads<'_>) -> bool {
        self.owed == 0
            || (self.found.is_empty()
                && self.owing.iter().zip(reads.bits).all(|(&owed, &named)| owed & named == 0)
                && reads.picks.iter().all(|&k| !self.owes(k)))
    }

    /// Replace a temporary null without touching another slot or changing
    /// the record snapshot used by a later transient fill.
    fn resolve_deferred(&mut self, i: usize, k: u32, entry: &Entry) -> bool {
        debug_assert!(Own::of(self.entries[i]) == Own::Deferred && self.owes(k));
        debug_assert!(entry.own != Own::Deferred);
        self.entries[i] = walked(self.entries[i], entry);
        self.lasts_mask |= 1u8 << (entry.lasts as u8);
        if !entry.owed {
            self.owed -= 1;
            self.owing[k as usize / 64] &= !(1 << (k % 64));
        }
        std::mem::replace(&mut self.words[k as usize], entry.word) != entry.word
    }

    /// Records non-heap table slots whose host view has a non-zero raw-buffer
    /// shift (`4, 8, or 12`), for packing into bits `28..29` on `packed_shifts` shaders.
    fn refresh_shifts(&mut self, host: &crate::descriptor::host::HostHeap) {
        self.shifted.clear();
        for (k, &w) in self.words.iter().enumerate() {
            if w & larp_shader::emit::BYTES_IN_HEAP == 0 {
                let sh = host.slot_shift(w);
                if sh != 0 && sh < 16 {
                    self.shifted.push((k as u32, sh >> 2));
                }
            }
        }
    }

    // Only a transient layout can carry entries. Still decode the live
    // descriptor for both paths, but never retain persistent snapshots.
    fn prepare_snapshots(&mut self, layout: u64) {
        self.records.clear();
        if layout != 0 {
            self.records.resize(self.entries.len(), [0; 4]);
        }
    }

    /// Save the binding and its pending work even when the word is unchanged.
    /// Only a changed word requires a new copy of the list.
    #[inline]
    fn write_entry(&mut self, i: usize, layout: u64, record: [u64; 4], entry: &Entry) -> bool {
        let e = self.entries[i];
        let k = (e & crate::tablefill::INDEX) as usize;
        let changed = entry.word != self.words[k];
        self.words[k] = entry.word;
        self.at[k] = i as u16 + 1;
        if layout != 0 {
            self.records[i] = record;
        }
        self.entries[i] = walked(e, entry);
        changed
    }

    /// Lazily allocates and sets slot `k`'s bit in `found` on the first
    /// non-carried entry during a transient carry build.
    #[inline]
    fn mark_found(&mut self, k: u32) {
        if self.found.is_empty() {
            self.found.resize(self.words.len().div_ceil(64), 0);
        }
        self.found[k as usize / 64] |= 1 << (k % 64);
    }

    /// Prepares `owing` and `owed` for a fresh (non-carried) build or retake.
    #[inline]
    fn reset_owing(&mut self) {
        self.owing.clear();
        self.owing.resize(self.words.len().div_ceil(64), 0);
        self.owed = 0;
    }

    #[inline]
    fn carry_entry(&mut self, i: usize, k: u32, old: u32, dirty_mask: u8, lasts_mask: &mut u8) {
        let lasts = Lasts::of(old);
        let dirty = dirty_mask & (1 << lasts as u8) != 0;
        self.entries[i] = if dirty { old | OWED } else { old };
        self.note_owed(k, dirty || old & OWED != 0, lasts, lasts_mask);
    }

    #[inline]
    fn note_owed(&mut self, k: u32, owed: bool, lasts: Lasts, lasts_mask: &mut u8) {
        *lasts_mask |= 1 << lasts as u8;
        if owed {
            self.owing[k as usize / 64] |= 1 << (k % 64);
            self.owed += 1;
        }
    }

    /// Marks standing entries whose `Lasts` class was invalidated as `OWED`
    /// and updates `owing` and `owed` in a single pass.
    fn mark_dirty_owed(&mut self, dirty_mask: u8) {
        debug_assert_eq!(self.owing.len(), self.words.len().div_ceil(64));
        for e in &mut self.entries {
            if *e & OWED == 0 && dirty_mask & (1u8 << (Lasts::of(*e) as u8)) != 0 {
                *e |= OWED;
                let k = (*e & crate::tablefill::INDEX) as usize;
                self.owing[k / 64] |= 1 << (k % 64);
                self.owed += 1;
            }
        }
    }

    /// Independent full scan for differential tests.
    #[cfg(test)]
    fn owe(&mut self) {
        self.owing.clear();
        self.owing.resize(self.words.len().div_ceil(64), 0);
        self.owed = 0;
        let mut mask = 0u8;
        for &e in &self.entries {
            mask |= 1u8 << (Lasts::of(e) as u8);
            if e & OWED != 0 {
                let k = (e & crate::tablefill::INDEX) as usize;
                self.owing[k / 64] |= 1 << (k % 64);
                self.owed += 1;
            }
        }
        self.lasts_mask = mask;
    }

    /// Whether the entry at slot `k` of the table is owed.
    fn owes(&self, k: u32) -> bool {
        self.owing.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0)
    }
}

/// How long the work of `readable`'s answer stands; with none, it is owed
/// at every read.
fn lasts_of(steady: Option<Steady>) -> Lasts {
    steady.map_or(Lasts::Buffers, Steady::lasts)
}

/// What a depth view does with its texture: `DEPTH_READ` if the view
/// writes no plane the format has (the title's read-only flags, with
/// which the host view is made), else `DEPTH_WRITE`
/// (`State::targets_used` notes each).
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// `staged`: the staged view the list took for `view`. What its making
/// resolved is used in place of resolving the view again: a buffer view's
/// copy (`crate::descriptor::stage`'s `Answer`), and what a use of a texture
/// view finds it to be (`crate::descriptor::host::TextureUse`: the view a
/// placed one stands for, the host copy, a cast, an alias). What is left
/// here is the list's and the command's: the note of the use, an alias's
/// copy, the cast's read or write, the twin's hold. Returns what a later use
/// of the view in the same list needs ([`Steady`]); none: all of this again.
///
/// A buffer view's copy whose card buffer is the layer's
/// (`Shadow::only_held`: the fed heap, pieces, memory the GPU owns, a
/// buffer object's copy) needs of the list only that it hold the copy
/// (`Shadow::owned_use`), so the answer stands while the list does; of a
/// buffer object's copy, until a write lock on an object opens (the use
/// under an open lock is noted, `crate::bufobj::opened`). Any other copy
/// gets its refresh step, which stands until the list's refreshes are
/// emptied. Shaders' writes through a copy whose writes do not stay are
/// declared at every use.
fn readable(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    staged: Option<&crate::descriptor::stage::Taken>,
) -> Lookup<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    #[cfg(feature = "diagnostics")]
    let _timed = drawstat::span(drawstat::READABLE, drawstat::READABLE_T);
    #[cfg(feature = "diagnostics")]
    crate::texevents::picked(view);
    #[cfg(feature = "diagnostics")]
    if let View::Shader(resource, _) = view
        && crate::descriptor::host::is_texture_view(view)
    {
        crate::texevents::drawn_object(*resource as crate::object::This);
    }
    // Diagnostics: what the ask found.
    #[cfg(feature = "diagnostics")]
    let mut found = drawstat::OTHER;
    const UNORDERED_ACCESS: u32 = 0x8;
    // A view of nothing: nothing to make readable, now or later.
    if crate::descriptor::stage::of_nothing(view) {
        #[cfg(feature = "diagnostics")]
        drawstat::add(found, 1);
        return Ok(Some(Steady::Any));
    }
    let mut steady = None;
    // A texture view's resolution, kept by its staged view.
    let kept = staged.and_then(crate::descriptor::stage::Taken::texture);
    #[cfg(feature = "diagnostics")]
    if let Some(kept) = kept {
        use crate::descriptor::host::texture_check;
        drawstat::add(drawstat::TEXTURE_KEPT, 1);
        texture_check::compare(view, kept);
    }
    let fresh_placed;
    let placed = match kept {
        Some(kept) => kept.placed.as_ref(),
        None => {
            fresh_placed = crate::descriptor::host::placed_texture(view);
            fresh_placed.as_ref()
        }
    };
    let view = placed.unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    let fresh;
    let copy = match staged.and_then(crate::descriptor::stage::Taken::answer) {
        Some((resolved, _stamp, _range)) => {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_STAGED, 1);
                let (shadow, address, len) = resolved;
                let now = crate::descriptor::host::buffer_copy(view);
                resolved_check::compare(
                    Asker::TableView.words(),
                    "the staged view",
                    address,
                    len,
                    _stamp,
                    Some(_range),
                    Some((shadow, address, len)),
                    now.as_ref().map(|(s, a, l)| (&**s, *a, *l)),
                );
            }
            resolved.0.used_again();
            Some(resolved)
        }
        // A view of a texture has no buffer copy.
        None if kept.is_some() => None,
        None => {
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::buffer_range(view).is_some_and(|r| r.1 > 0) {
                drawstat::add(drawstat::FINDS + Asker::TableView as usize, 1);
            }
            fresh = crate::descriptor::host::try_buffer_copy(view)?;
            fresh.as_ref().map(|(copy, address, len)| (&**copy, *address, *len))
        }
    };
    if let Some((shadow, address, len)) = copy {
        let who = match kind {
            ResourceType::Srv => Who::TableSrv,
            ResourceType::Uav => Who::TableUav,
            ResourceType::Cbv => Who::TableCbv,
            _ => Who::TableOther,
        };
        // Shaders' writes through it stay in the buffer, with nothing to
        // declare: the fed heap. Through any other copy they are declared at
        // every use.
        let declared = kind == ResourceType::Uav && !shadow.writes_stay();
        if shadow.only_held() {
            let _first = shadow.owned_use(list, address, len, Ask::sized(who, len));
            steady = match (shadow.uploaded(), declared) {
                (_, true) => None,
                (true, false) => Some(Steady::Object),
                (false, false) => Some(Steady::Held { writes: shadow.writes_stay() }),
            };
            #[cfg(feature = "diagnostics")]
            {
                found = drawstat::BUFFER_OWNED;
                drawstat::add(if _first { drawstat::OWNED_FIRST } else { drawstat::OWNED_AGAIN }, 1);
                drawstat::add(drawstat::OWNED_OBJECT, u64::from(matches!(steady, Some(Steady::Object))));
            }
        } else {
            shadow.refresh(list, address, len, Ask::sized(who, len));
            if !declared {
                steady = Some(Steady::Read);
            }
            #[cfg(feature = "diagnostics")]
            {
                found = drawstat::BUFFER_REFRESH;
                drawstat::add(drawstat::REFRESHES, 1);
            }
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::UNORDERED_DECLARED, u64::from(declared));
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() {
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    if found == drawstat::OTHER && view.is_buffer() {
        found = drawstat::BUFFER_NONE;
    }
    // A texture view's host side, asked by the uses below that read it
    // (`crate::descriptor::host::TextureSide`) unless it was kept.
    let mut asked = None;
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE;
            }
            let this = *resource as This;
            // Its host side: whether it is a view the title placed in
            // another format that is a view of the texture the host writes
            // there (`crate::formatviews`), its host copy, and an alias.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE_RESOLVED, u64::from(side.copy.is_some()));
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let alias = side.alias.map(|source| source as This);
            let aliased = alias.is_some_and(|source| crate::texture::alias(list, this, source));
            // Diagnostics: a use of a texture the title fills.
            #[cfg(feature = "diagnostics")]
            if !aliased
                && let Some(copy) = &side.copy
                && copy.title_written()
            {
                crate::texture::used(this);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = aliased;
            if let Some(copy) = &side.copy {
                // Read through a view in another format by a command that
                // also writes it (`CS_ScreenProbes_PrefilterRadianceMips`):
                // the command's use of it is the write, as the console
                // reads the memory as it is.
                let written_here = side.cast && {
                    CAST_USE_DIRTY.set(true);
                    CAST_USE.with_borrow_mut(|c| c.read(*resource))
                };
                if !written_here {
                    const SHADER_READ: u32 = 0x40 | 0x80;
                    list.uses(this, copy, SHADER_READ);
                }
                // Read again in the list, the note stands until a texture
                // of the list is written: but a view placed by the title,
                // an alias's copy, and a depth texture (a draw between may
                // write it) are asked at every use.
                const DEPTH_STENCIL: u32 = 0x2;
                if placed.is_none() && alias.is_none() && copy.flags() & DEPTH_STENCIL == 0 {
                    steady = Some(Steady::Texture);
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::read(*resource as usize, &d);
                if d.Flags.0 & 7 == 0 {
                    tracing::trace!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "texture read: a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE_UNORDERED;
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Its host side: its host copy and a depth texture's twin.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                drawstat::add(drawstat::TEXTURE_RESOLVED, 1);
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::written(*resource as usize, &d);
            }
            if let Some(copy) = &side.copy {
                list.uses(*resource as This, copy, UNORDERED_ACCESS);
                match &side.twin {
                    // Unordered access to a depth texture is its colour
                    // twin's, which holds what the texture does from the
                    // title's barrier into that layout on
                    // (`HostList::twin_in`).
                    Some(twin) => list.holds_twin(twin),
                    None => {
                        CAST_USE_DIRTY.set(true);
                        CAST_USE.with_borrow_mut(|c| c.wrote(*resource));
                    }
                }
            }
        }
        _ => {}
    }
    #[cfg(feature = "diagnostics")]
    drawstat::add(found, 1);
    Ok(steady)
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        // A ray-tracing structure (dimension 11): its location.
        Some(View::Shader(0, Some(d))) if d[1] == 11 => {
            format!("structure at {:#x}", u64::from(d[4]) | u64::from(d[5]) << 32)
        }
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // Read through the kernel, not in place.
            let mut bytes = [0u8; 16];
            crate::host::read_into(*address as *const u8, &mut bytes);
            let v: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap_or_default()));
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

#[derive(Debug, PartialEq, Eq)]
enum IndexedDraw<P> {
    Unavailable,
    Unsupported,
    Ready { pipeline: P, expand_rects: bool },
}

fn skip_masked_draw(class: Quad, first_stage_stores: impl FnOnce() -> bool) -> bool {
    matches!(class, Quad::Pixels(0, _)) && !first_stage_stores()
}

/// Peeking alone never queues a lazy pipeline. Request it before checking
/// rectangle support and keep that same pipeline for binding.
fn resolve_indexed<P>(
    topology: u32,
    request: impl FnOnce() -> Option<(P, RectMode)>,
) -> IndexedDraw<P> {
    let Some((pipeline, mode)) = request() else {
        return IndexedDraw::Unavailable;
    };
    let expand_rects = match (topology, mode) {
        (RECTANGLES, RectMode::None) => return IndexedDraw::Unsupported,
        // Only zero-GS replacements discard the index buffer. Geometry
        // shaders consume the title's original indexed triangles.
        (RECTANGLES, RectMode::ExpandTriangles) => true,
        _ => false,
    };
    IndexedDraw::Ready { pipeline, expand_rects }
}

/// What one draw or dispatch does with textures it may also read through
/// a view in another format ([`CAST_USE`]).
struct CastUse {
    written: Vec<usize>,
    /// Diagnostics: those read through such a view, and whether one is
    /// both (counted, `crate::formatviews::both_ways`).
    #[cfg(feature = "diagnostics")]
    read: Vec<usize>,
    #[cfg(feature = "diagnostics")]
    both: bool,
}

impl CastUse {
    fn clear(&mut self) {
        self.written.clear();
        #[cfg(feature = "diagnostics")]
        {
            self.read.clear();
            self.both = false;
        }
    }

    /// The command reads `texture` through a view in another format:
    /// whether it moved it to unordered access already.
    fn read(&mut self, texture: usize) -> bool {
        let written = self.written.contains(&texture);
        #[cfg(feature = "diagnostics")]
        {
            self.read.push(texture);
            self.both |= written;
        }
        written
    }

    /// The command moves `texture` to unordered access.
    fn wrote(&mut self, texture: usize) {
        self.written.push(texture);
        #[cfg(feature = "diagnostics")]
        if !self.read.is_empty() && self.read.contains(&texture) {
            self.both = true;
        }
    }
}

/// Fixed-function state, straight onto the host list.
fn viewports_eq(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.TopLeftX.to_bits() == y.TopLeftX.to_bits()
                && x.TopLeftY.to_bits() == y.TopLeftY.to_bits()
                && x.Width.to_bits() == y.Width.to_bits()
                && x.Height.to_bits() == y.Height.to_bits()
                && x.MinDepth.to_bits() == y.MinDepth.to_bits()
                && x.MaxDepth.to_bits() == y.MaxDepth.to_bits()
        })
}

fn rects_eq(a: &[RECT], b: &[RECT]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.left == y.left && x.top == y.top && x.right == y.right && x.bottom == y.bottom)
}

fn f32_array_eq<const N: usize>(a: &[f32; N], b: &[f32; N]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds()) {
        // The list's `ID3D12GraphicsCommandList7`, already held, has
        // `OMSetDepthBounds` (from List1): no QueryInterface per call.
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { list.list7.OMSetDepthBounds(min, max) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_draws_track_continuous_frames_and_reset_on_a_light_frame() {
        let world = WorldDraws::new();
        assert_eq!(world.elapsed(), None);
        assert!(!world.presented(499));
        assert!(world.presented(999));
        let start = world.since_ms.load(Ordering::Relaxed);
        assert_ne!(start, 0);
        assert!(world.elapsed().is_some());
        assert!(world.presented(1600));
        assert_eq!(world.since_ms.load(Ordering::Relaxed), start);
        assert!(!world.presented(2099));
        assert_eq!(world.elapsed(), None);
        assert!(world.presented(2599));
        assert!(world.elapsed().is_some());
        assert!(!world.presented(0));
        assert_eq!(world.elapsed(), None);
    }

    #[test]
    fn promoted_texture_write_refreshes_only_texture_readiness_and_keeps_both_slots() {
        let mut state = State::default();
        let buffer = (7, 3, 1, 11);
        let texture = (7, 4, 1, 2);
        state.prepare_table_srv_cache((12, 4), 2, 1);
        state.table_srv_slot_cache.insert(buffer, PromotedTableSlot::buffer(17, 4));
        state.table_srv_slot_cache.insert(
            texture,
            PromotedTableSlot { slot: 18, bias: 0, steady: Some(Steady::Texture), texture_writes: 8 },
        );
        let mut reads = 0;
        for writes in [8, 9, 9] {
            state.prepare_table_srv_cache((12, 4), 2, 1);
            let slot = state.table_srv_slot_cache.get_mut(&buffer).unwrap();
            assert_eq!(slot.reuse(ResourceType::Srv, false, writes, || panic!("buffer refreshed")).unwrap(), (17, 4));
            let slot = state.table_srv_slot_cache.get_mut(&texture).unwrap();
            let binding = slot.reuse(ResourceType::Srv, false, writes, || {
                reads += 1;
                Ok(Some(Steady::Texture))
            });
            assert_eq!(binding.unwrap(), (18, 0));
            assert_eq!(reads, writes - 8);
        }
        state.prepare_table_srv_cache((12, 5), 2, 1);
        assert!(state.table_srv_slot_cache.is_empty());
    }

    #[test]
    fn promoted_table_hits_repeat_unsteady_reads_and_writes_unless_staged() {
        let mut slot = PromotedTableSlot { slot: 17, bias: 4, steady: None, texture_writes: 0 };
        let mut reads = 0;
        for _ in 0..2 {
            let binding = slot.reuse(ResourceType::Srv, false, 0, || {
                reads += 1;
                Ok(None)
            });
            assert_eq!(binding.unwrap(), (17, 4));
        }
        assert_eq!(reads, 2);
        assert!(slot.reuse(ResourceType::Srv, false, 0, || Err(UploadUnavailable)).is_err());
        assert!(slot.reuse(ResourceType::Srv, true, 0, || panic!("already staged")).is_ok());

        let mut steady = PromotedTableSlot { steady: Some(Steady::Read), ..slot };
        assert!(steady.reuse(ResourceType::Srv, false, 0, || panic!("still ready")).is_ok());
        assert!(steady.reuse(ResourceType::Uav, false, 0, || Err(UploadUnavailable)).is_err());
        assert!(steady.reuse(ResourceType::Uav, true, 0, || panic!("already declared")).is_ok());
    }

    #[test]
    fn promoted_piece_read_write_read_replaces_the_cpu_snapshot() {
        let mut state = State::default();
        let key = (7, 3, 16);
        let direct = (8, 1, 16);
        let system = [1u8, 2, 3, 4];
        let mut scratch = [0xff; 16];
        let mut read = |epoch, unwritten: Option<u64>| {
            state.prepare_srv_cache((12, 4), epoch, 2);
            if let Some(hit) = state.cached_srv(key) {
                return hit;
            }
            match unwritten {
                Some(from) => state.pad_unwritten_piece(key, from, system.len(), 0x9000, &mut scratch).unwrap(),
                None => state.cache_srv_snapshot(key, 0xa000),
            }
        };
        assert_eq!(read(4, Some(system.as_ptr() as u64)), (0x9000, 0));
        let other = [0xffu8; 4];
        assert_eq!(read(4, Some(other.as_ptr() as u64)), (0x9000, 0)); // scratch hit, no second CPU read
        // gpu_written makes readable_unwritten return None for the same piece.
        assert_eq!(read(5, None), (0xa000, 0));
        assert_eq!(&scratch[..4], &system);
        assert_eq!(&scratch[4..], &[0; 12]);
        assert!(!state.srv_gpu_cache.contains_key(&key));
        state.srv_gpu_cache.insert(direct, (0xb000, 4));
        state.prepare_srv_cache((12, 4), 6, 2);
        assert_eq!(state.cached_srv(key), None);
        assert_eq!(state.cached_srv(direct), Some((0xb000, 4)));
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an isolated D3D12 device and buffer registry"]
    fn promoted_constants_after_unrelated_barrier_reuse_cpu_scratch() {
        let list = crate::host::host().expect("D3D12 host").new_list().unwrap();
        let mut state = State::default();
        list.bump_indirect_epoch();
        let bytes = [0u8; 512];
        let base = bytes.as_ptr() as u64;
        let address = base + 4;
        crate::shadow::register(1, base, bytes.len() as u64);
        let shadow = crate::shadow::find(address, 16).unwrap();
        assert_ne!(shadow.gpu(address) % 256, 0);
        let mut slot = [0u64; 4];
        let handle = slot.as_mut_ptr() as u64;
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[address as u32, (address >> 32) as u32, 16, 0], handle);
        state.set_table(false, 0, handle);
        state.prepare_cbv_cache(list.refresh_key(), list.indirect_epoch(), crate::descriptor::stage::seq());
        let first = state.promoted_cbv_gpu(&list, false, 0, 0).unwrap();
        assert_ne!(first, 0);
        assert_eq!(state.cbv_gpu_cache.get(&(address, 16)), Some(&first));
        assert_eq!(state.promoted_cbv_gpu(&list, false, 0, 0).unwrap(), first);
        // A loose window starting in the null page is declined. No memory
        // at this synthetic address is read or submitted.
        assert!(crate::shadow::find(0x10004, 16).is_none());
        assert!(state.promoted_constant_shadow(&list, 0x10004, 16).unwrap().is_none());
        shadow.gpu_writes(&list, address + 16, 4);
        assert_eq!(promoted_mirror_source(&list, address, 16), PromotedSource::Cpu);
        shadow.gpu_writes(&list, address + 12, 4);
        list.bump_indirect_epoch();
        state.prepare_cbv_cache(list.refresh_key(), list.indirect_epoch(), crate::descriptor::stage::seq());
        assert_eq!(promoted_mirror_source(&list, address, 16), PromotedSource::Card);
        assert_ne!(state.promoted_cbv_gpu(&list, false, 0, 0).unwrap(), first);
        assert!(!state.cbv_gpu_cache.contains_key(&(address, 16)));
        list.close();
        list.release();
        crate::shadow::unregister(1, base);
    }

    #[test]
    fn promoted_shadow_is_optional_only_for_ordered_cpu_fills() {
        let missing = || Ok(None::<u64>);
        assert!(PromotedSource::Cpu.shadow::<u64>(|| panic!("unnecessary lookup")).unwrap().is_none());
        assert!(PromotedSource::Flight.shadow(missing).unwrap().is_none());
        assert!(PromotedSource::Flight.shadow::<u64>(|| Err(UploadUnavailable)).is_err());
        assert!(PromotedSource::Card.shadow(missing).is_err());
    }

    #[test]
    fn prepare_table_srv_cache_clears_fed_table_srv_cache_on_refresh_change() {
        let mut state = State::default();
        state.prepare_table_srv_cache((1, 1), 0, 0);
        state.fed_table_srv_cache.insert((7, 0x1000, 64), (11, 0));
        state.table_srv_slot_cache.insert((7, 1, 1, 11), PromotedTableSlot::buffer(12, 0));
        state.prepare_table_srv_cache((2, 1), 0, 0);
        assert!(state.table_srv_slot_cache.is_empty());
        assert!(state.fed_table_srv_cache.is_empty());
    }

    #[test]
    fn sent_sync_cbv_epoch_forgets_only_cbvs_when_epoch_advances() {
        let mut sent = Sent::default();
        sent.at(true, 0).kind = Arg::Cbv as u8;
        sent.at(true, 0).value = 0x1000;
        sent.at(true, 1).kind = Arg::Table as u8;
        sent.at(true, 1).value = 0x2000;
        sent.sync_cbv_epoch(true, 0);
        assert_eq!(sent.at(true, 0).kind, Arg::Cbv as u8);
        assert_eq!(sent.at(true, 1).kind, Arg::Table as u8);
        sent.sync_cbv_epoch(true, 1);
        assert_eq!(sent.at(true, 0).kind, 0);
        assert_eq!(sent.at(true, 1).kind, Arg::Table as u8);
    }

    #[test]
    fn promoted_snapshot_blocks_on_concurrent_persistent_table_rewrite() {
        const TABLE_IDX: u32 = 17;
        let mut slots = [[0u64; 4]; 2];
        let table = slots.as_mut_ptr() as u64;
        let addr_for = move |epoch: u32| 0x4000_0000u64 + u64::from(epoch) * 256;
        let write_epoch = move |epoch: u32, pause: bool| {
            let addr = addr_for(epoch);
            let desc = [addr as u32, (addr >> 32) as u32, 256, 0];
            crate::descriptor::create_cbv(std::ptr::null_mut(), &desc, table);
            if pause {
                std::thread::yield_now();
            }
            crate::descriptor::create_cbv(std::ptr::null_mut(), &desc, table + 32);
        };
        write_epoch(1, false);

        let mut state = State::default();
        state.set_table_noted(true, 0, table, None);
        state.table_slots[1][0].described = Described::Persistent(TABLE_IDX);

        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let writer_done = std::sync::Arc::clone(&done);
        let writer = std::thread::spawn(move || {
            for epoch in 2u32..=400 {
                let rewrite = crate::list::thin_drain();
                assert!(rewrite.is_some(), "deferred table rewrite lock must be active");
                crate::list::table_writing(TABLE_IDX);
                write_epoch(epoch, true);
                drop(rewrite);
            }
            writer_done.store(true, std::sync::atomic::Ordering::Release);
        });

        let mut checks = 0u32;
        while !done.load(std::sync::atomic::Ordering::Acquire) || checks < 64 {
            state.promoted_records.clear();
            state.snapshot_promoted_slot(None, true, 0, |capture| {
                capture(0);
                capture(1);
            });
            let w0 = state.promoted_record_words(true, 0, 0, table);
            let w1 = state.promoted_record_words(true, 0, 1, table);
            assert_eq!(w0, w1, "promoted snapshot observed torn cross-frame persistent table entries");
            checks += 1;
            if checks > 50_000 {
                break;
            }
        }
        writer.join().unwrap();
    }

    #[test]
    fn promoted_same_list_write_forces_card_reads_for_padded_srv_and_cbv() {
        let mut state = State::default();
        let srv = (7, 3, 16);
        let cbv = (0x1004, 4);
        let no_flights = |_, _| false;
        state.prepare_srv_cache((12, 4), 0, 2);
        state.prepare_cbv_cache((12, 4), 0, 2);
        assert_eq!(promoted_source(cbv.0 as usize, 4, false, no_flights), PromotedSource::Cpu);
        state.cache_srv_snapshot(srv, 0x9000);
        state.cbv_gpu_cache.insert(cbv, 0x9100);

        // A store on this list advances the epoch before it is a flight.
        // Both reads miss and must use the shadow, even on a second miss
        // after the caches have already observed the new epoch.
        for epoch in [1, 1, 2] {
            state.prepare_srv_cache((12, 4), epoch, 2);
            state.prepare_cbv_cache((12, 4), epoch, 2);
            assert_eq!(state.cached_srv(srv), None);
            assert_eq!(state.cbv_gpu_cache.get(&cbv), None);
            assert_eq!(promoted_source(cbv.0 as usize, cbv.1 as usize, true, no_flights), PromotedSource::Card);
        }
    }

    #[test]
    fn promoted_cpu_fills_exclude_in_flight_writes_to_the_source() {
        let writes = |from, to| from < 0x1020 && 0x1010 < to;
        assert_eq!(promoted_source(0x1000, 20, false, writes), PromotedSource::Flight);
        assert_eq!(promoted_source(0x101c, 8, false, writes), PromotedSource::Flight);
        assert_eq!(promoted_source(0x1000, 16, false, writes), PromotedSource::Cpu); // only the zero padding overlaps
        assert_eq!(promoted_source(0x1020, 4, false, writes), PromotedSource::Cpu);
        assert_eq!(promoted_source(0x101c, 8, true, writes), PromotedSource::Card);
    }

    #[test]
    fn promoted_cbv_scratch_expires_on_indirect_epoch_change() {
        let mut state = State::default();
        let range = (0x1004, 64);
        state.prepare_cbv_cache((12, 4), 8, 2);
        state.cbv_gpu_cache.insert(range, 0x9000);
        state.prepare_cbv_cache((12, 4), 8, 2);
        assert_eq!(state.cbv_gpu_cache[&range], 0x9000);
        state.prepare_cbv_cache((12, 4), 9, 2);
        assert!(state.cbv_gpu_cache.is_empty());
    }

    #[test]
    fn resolved_quad_mask_suppresses_only_empty_draws_without_stage_stores() {
        assert!(skip_masked_draw(Quad::Pixels(0, false), || false));
        assert!(!skip_masked_draw(Quad::Pixels(0, false), || true));
        assert!(!skip_masked_draw(Quad::Pixels(1, true), || panic!("visible")));
        assert!(!skip_masked_draw(Quad::Whole, || panic!("whole")));
    }

    #[test]
    fn indexed_rectangles_request_a_lazy_pipeline_before_classifying_it() {
        use IndexedDraw::{Ready, Unavailable, Unsupported};

        const TRIANGLE_LIST: u32 = 4;
        let indexed = Ready { pipeline: 42, expand_rects: false };
        let expanded = Ready { pipeline: 42, expand_rects: true };
        let mut requests = 0;
        let mut request = || {
            requests += 1;
            (requests > 1).then_some((42, RectMode::GeometryShader))
        };
        assert_eq!(resolve_indexed(RECTANGLES, &mut request), Unavailable);
        assert_eq!(resolve_indexed(RECTANGLES, request), indexed);
        assert_eq!(requests, 2);

        let draw = |topology, mode| resolve_indexed(topology, || Some((42, mode)));
        assert_eq!(draw(RECTANGLES, RectMode::None), Unsupported);
        assert_eq!(draw(RECTANGLES, RectMode::ExpandTriangles), expanded);
        assert_eq!(draw(TRIANGLE_LIST, RectMode::None), indexed);
        assert_eq!(draw(TRIANGLE_LIST, RectMode::ExpandTriangles), indexed);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn preparation_failures_separate_steps_and_paths_across_workers() {
        use PrepFailure::{Bind, Geometry, Pipeline, Setup};
        use PrepPath::{Direct, Indirect};

        let shards = [DrawCounterShard::new(), DrawCounterShard::new()];
        shards[0].failed(Direct, Pipeline);
        shards[1].failed(Direct, Pipeline);
        shards[0].failed(Direct, Geometry);
        shards[1].failed(Indirect, Bind);
        shards[0].failed(Indirect, Setup);
        shards[1].failed(Indirect, Setup);
        assert_eq!(Direct.take(&shards), [2, 0, 1, 0]);
        assert_eq!(Indirect.take(&shards), [0, 1, 0, 2]);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn preparation_failure_drains_only_consume_the_requested_interval_and_path() {
        use PrepFailure::{Bind, Geometry, Pipeline, Setup};
        use PrepPath::{Direct, Indirect};

        let shards = [DrawCounterShard::new()];
        shards[0].failed(Indirect, Pipeline);
        shards[0].failed(Direct, Bind);
        assert_eq!(Direct.take(&shards), [0, 1, 0, 0]);
        assert_eq!(Direct.take(&shards), [0; 4]);
        shards[0].failed(Direct, Setup);
        shards[0].failed(Indirect, Geometry);
        assert_eq!(Indirect.take(&shards), [1, 0, 1, 0]);
        assert_eq!(Indirect.take(&shards), [0; 4]);
        assert_eq!(Direct.take(&shards), [0, 0, 0, 1]);
    }

    #[test]
    fn graphics_bind_marker_matches_the_dump_layout() {
        use std::mem::{offset_of, size_of};

        assert_eq!(size_of::<GraphicsBindMarker>(), 80);
        assert_eq!(offset_of!(GraphicsBindMarker, tag), 0);
        assert_eq!(offset_of!(GraphicsBindMarker, blob), 8);
        assert_eq!(offset_of!(GraphicsBindMarker, list_id), 40);
        assert_eq!(offset_of!(GraphicsBindMarker, list), 48);
        assert_eq!(offset_of!(GraphicsBindMarker, pso), 56);
        assert_eq!(offset_of!(GraphicsBindMarker, root), 64);
        assert_eq!(offset_of!(GraphicsBindMarker, mesh), 72);
        assert_eq!(offset_of!(GraphicsBindMarker, prewarmed), 73);
        assert_eq!(offset_of!(GraphicsBindMarker, compute_list), 74);
        assert_eq!(offset_of!(GraphicsBindMarker, compute_pso), 75);
        assert_eq!(offset_of!(GraphicsBindMarker, has_pso_unk), 76);
        assert_eq!(offset_of!(GraphicsBindMarker, has_root_unk), 77);
    }

    #[test]
    fn complete_binding_after_a_missing_target_must_refresh_the_gbuffer() {
        let resolve = |handle: u64| (handle != 0).then_some(handle);
        let incomplete = [1, 2, 0, 3, 4, 5, 6];
        let surviving: Vec<_> = incomplete.into_iter().filter_map(resolve).collect();
        let complete = [1, 2, 3, 4, 5, 6];
        assert!(!same_target_views(incomplete.len(), &surviving, &complete, resolve));
        assert!(same_target_views(complete.len(), &surviving, &complete, resolve));
        assert!(!same_target_views(complete.len(), &surviving, &[1, 2, 0, 4, 5, 6], resolve));
        assert!(!same_target_views(complete.len(), &surviving, &[1, 2, 4, 3, 5, 6], resolve));
    }

    #[test]
    fn persistent_snapshot_keeps_whole_records_and_out_of_layout_halves_across_rewrites() {
        let mut table = [[1u64, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]];
        let built = Built {
            entries: vec![2 | (crate::tablefill::UAV << crate::tablefill::CLASS_SHIFT), 0, 3],
            ..Default::default()
        };
        let reads = Reads { named: &[], bits: &[], picks: &[], slot_bits: None };
        let mut snapshot = TableSnapshot::default();
        let capture = |snapshot: &mut TableSnapshot, table: &[[u64; 4]]| {
            snapshot.capture(&built, true, 0, reads, &[8, 24], |k| {
                table_record(table.as_ptr() as u64, table.len() as u32, k)
            });
        };
        capture(&mut snapshot, &table);
        table.fill([99; 4]);
        let address = table.as_ptr() as u64;
        assert_eq!(bind_record(Some(&snapshot.entries), address, 3, 0, 2), [9, 10, 11, 12]);
        assert_eq!(bind_record(None, address, 3, 0, 2), [99; 4]);
        assert_eq!(bind_record(None, address, 3, 0, 3), [0; 4]);
        assert_eq!(snapshot.entries, [[9, 10, 11, 12], [1, 2, 3, 4], [0; 4]]);
        assert_eq!(snapshot.halves, [[5, 6, 7, 8], [0; 4]]);
        capture(&mut snapshot, &table);
        assert_eq!(snapshot.entries, [[99; 4], [99; 4], [0; 4]]);
        assert_eq!(snapshot.halves, [[99; 4], [0; 4]]);
        assert!(built.records.is_empty());
    }

    #[test]
    fn transient_half_dwords_stays_on_standing_fast_path() {
        let mut heap = crate::descriptor::test_view_heap();
        let mut records = [[0u64; 4]; 32];
        heap.start = records.as_mut_ptr() as u64;
        let mut live = crate::descriptor::stage::Live::default();
        live.begin();
        let reads = Reads { named: &[], bits: &[], picks: &[1], slot_bits: None };
        let halves = [8, 9];
        let mut built = Built {
            made: true,
            words: vec![13, 17],
            count: 2,
            chunk: 7,
            offset: 96,
            ..Default::default()
        };
        let words = built.words.as_ptr();
        let now = Counts::default();
        assert!(!built.reuse_standing(now, reads, 2, true, &halves, |_, _| true));
        // R16_UINT uses the standing words. R16_FLOAT needs exactly one
        // unsigned twin, even when two half dwords name the same entry.
        for format in [57, 54] {
            let desc = [format, 1, 0, 0, 0, 0, 0, 0, 0, 0];
            crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &desc, heap.start + 32);
            let mut snapshot = TableSnapshot::default();
            snapshot.capture(&built, true, 0, reads, &halves, |k| table_record(heap.start, 32, k));
            let mut expected = Vec::new();
            half_twins(&heap, &live, heap.start, &halves, Some(&snapshot.halves), &mut expected);
            assert!(built.reuse_standing(now, reads, 2, false, &halves, |_, _| false));
            let mut twins = Vec::new();
            half_twins(&heap, &live, heap.start, &halves, None, &mut twins);
            assert_eq!(twins, expected);
            assert_eq!(twins.len(), usize::from(format == 54));
            let placed = built.placement(3, At::Slot(3), 2, !twins.is_empty(), None);
            if format == 57 {
                let p = placed.unwrap();
                assert!(matches!(p.source, Source::Table(At::Slot(3))));
                assert_eq!((p.slot, p.chunk, p.offset, p.len), (3, 7, 96, 2));
            } else {
                assert!(placed.is_none());
                assert!(matches!(&twins[0].2, View::Shader(_, Some(desc)) if desc[0] == 57));
            }
            assert!(built.made);
            assert_eq!(built.words, [13, 17]);
            assert_eq!(built.words.as_ptr(), words);
        }
    }

    #[test]
    fn persistent_byte_view_miss_requires_a_guarded_snapshot() {
        let mut built = Built {
            made: true,
            words: vec![13, 17],
            bytes: vec![1],
            chunk: 7,
            offset: 96,
            ..Default::default()
        };
        let reads = Reads { named: &[], bits: &[2], picks: &[], slot_bits: Some(&[2]) };
        let now = Counts::default();
        assert!(!built.reuse_standing(now, reads, 2, true, &[], |_, _| false));
        assert!(built.reuse_standing(now, reads, 2, true, &[], |chunk, offset| (chunk, offset) == (7, 96)));
    }

    #[test]
    fn boxed_lists_are_reused_after_reset() {
        let mut state = State::default();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        let transient = std::ptr::from_ref(state.built_mut(false, At::Slot(0)).as_ref());
        let persistent = std::ptr::from_ref(state.built_mut(false, At::Persistent(1)).as_ref());
        state.reset(std::ptr::null());
        assert_eq!(std::ptr::from_ref(state.built_mut(false, At::Slot(0)).as_ref()), transient);
        assert_eq!(std::ptr::from_ref(state.built_mut(false, At::Persistent(1)).as_ref()), persistent);
    }

    #[test]
    fn standing_snapshot_refreshes_named_and_picked_entries_in_layout_order() {
        let mut built = Built {
            entries: vec![65 | OWED, 1 | OWED, 7],
            at: vec![0; 66],
            words: vec![0; 66],
            ..Default::default()
        };
        built.at[65] = 1;
        built.at[1] = 2;
        built.at[7] = 3;
        built.owe();
        let mut named = vec![None; 66];
        named[65] = Some(ResourceType::Srv);
        let reads = Reads { named: &named, bits: &[0, 2], picks: &[1, 3, 7, 65, 100], slot_bits: None };
        let mut snapshot = TableSnapshot::default();
        snapshot.capture(&built, true, 0, reads, &[8], |_| [42; 4]);
        let mut visited = Vec::new();
        snapshot.capture(&built, false, 0, reads, &[], |k| {
            visited.push(k);
            [u64::from(k); 4]
        });
        assert_eq!(visited, [65, 1]);
        assert_eq!(snapshot.entries[..2], [[65; 4], [1; 4]]);
        assert!(snapshot.halves.is_empty());

        // A buffer invalidation makes slot 7 owed again. It also needs
        // its record when the stage takes a byte view without owed work.
        let dirty = built.counts.dirty_mask(Counts { buffers: 1, ..Default::default() });
        snapshot.capture(&built, false, dirty, reads, &[], |k| [100 + u64::from(k); 4]);
        assert_eq!(snapshot.entries[2], [107; 4]);
        built.bytes.push(7);
        snapshot.capture(&built, false, 0, reads, &[], |k| [200 + u64::from(k); 4]);
        assert_eq!(snapshot.entries[2], [207; 4]);
    }

    #[test]
    fn standing_snapshot_limits_guarded_reads_to_owed_and_slot_views() {
        let mut built = Built {
            entries: vec![65, 1 | OWED, 2, 3, 64 | OWED, 66],
            at: vec![0; 67],
            words: vec![0; 67],
            bytes: vec![65, 2, 3, 66],
            ..Default::default()
        };
        for (i, &e) in built.entries.iter().enumerate() {
            built.at[(e & crate::tablefill::INDEX) as usize] = i as u16 + 1;
        }
        built.owe();
        let mut named = [None; 67];
        for k in [1, 2, 3] {
            named[k] = Some(ResourceType::Srv);
        }
        let reads = Reads { named: &named, bits: &[0b1110], picks: &[2, 64, 65, 66], slot_bits: Some(&[4, 2]) };
        let mut snapshot = TableSnapshot::default();
        let mut visit = |reads, dirty| {
            let mut visited = Vec::new();
            snapshot.capture(&built, false, dirty, reads, &[3 * 8], |k| {
                visited.push(k);
                [u64::from(k); 4]
            });
            assert_eq!(snapshot.halves, [[3; 4]]);
            visited
        };
        // The final read is the independent half view. A named pick is read once.
        assert_eq!(visit(reads, 0), [1, 2, 64, 65, 3]);
        assert_eq!(visit(Reads { slot_bits: Some(&[]), ..reads }, 0), [1, 64, 3]);
        assert_eq!(visit(Reads { slot_bits: None, ..reads }, 0), [1, 2, 3, 64, 65, 66, 3]);
        assert_eq!(visit(reads, 1 << Lasts::Buffers as u8), [1, 2, 3, 64, 65, 66, 3]);
    }

    #[test]
    fn compact_entry_preserves_every_walk_flag_and_layout_bit() {
        assert_eq!(size_of::<Option<Entry>>(), 8);
        let layout = (1 << LASTS_SHIFT) - 1;
        for own in [Own::None, Own::View, Own::Refused, Own::Place, Own::Deferred] {
            for lasts in [Lasts::Buffers, Lasts::Opening, Lasts::List, Lasts::Textures] {
                for owed in [false, true] {
                    let entry = Entry { word: u32::MAX, owed, lasts, own };
                    let bits = walked(u32::MAX, &entry);
                    assert_eq!(bits & layout, layout);
                    assert_eq!(bits & OWED != 0, owed);
                    assert_eq!(Lasts::of(bits), lasts);
                    assert!(Own::of(bits) == own);
                }
            }
        }
    }

    #[test]
    fn table_scratch_survives_a_failed_bind_and_drops_oversized_storage_on_reset() {
        let mut state = State::default();
        state.clear();
        assert!(state.scratch.tables.is_none());
        let failed = state.with_table_scratch(|_, scratch| {
            scratch.words.push(7);
            scratch.starts.push(Placed { slot: 0, source: Source::Own(0), len: 1, chunk: 0, offset: 0 });
            scratch.twins.push((0, View::Constant(1, 8), View::Constant(2, 8)));
            None::<()>
        });
        assert!(failed.is_none());
        let saved = state.scratch.tables.as_deref().unwrap();
        assert!(saved.twins.is_empty());
        let ptr = std::ptr::from_ref(saved);
        state.with_table_scratch(|_, scratch| {
            assert_eq!(std::ptr::from_ref(scratch), ptr);
            assert!(scratch.words.is_empty() && scratch.starts.is_empty());
            scratch.words.reserve(crate::host::KEEP_BYTES / size_of::<u32>() + 1);
            scratch.snapshot.entries.reserve(crate::host::KEEP_BYTES / size_of::<[u64; 4]>() + 1);
            scratch.snapshot.halves.push([1; 4]);
            scratch.selected.push(2);
            scratch.twins.push((2, View::Constant(3, 8), View::Constant(4, 8)));
            scratch.viewed.push((2, ResourceType::Srv, 0));
            scratch.kinds.push(Some(ResourceType::Srv));
        });
        assert!(state.scratch.tables.as_deref().unwrap().twins.is_empty());
        state.clear();
        let saved = state.scratch.tables.as_deref().unwrap();
        assert_eq!(saved.words.capacity(), 0);
        assert_eq!(saved.snapshot.entries.capacity(), 0);
        assert!(saved.snapshot.halves.is_empty());
        assert!(saved.selected.is_empty() && saved.viewed.is_empty() && saved.kinds.is_empty());
    }

    #[test]
    fn descriptor_rebuild_updates_the_binding_and_owed_work_with_or_without_snapshots() {
        // Entry zero names slot 65, in the second word of the owed mask.
        let mut built = Built::default();
        built.entries.push(65);
        built.words.resize(66, 0);
        built.at.resize(66, 0);
        built.prepare_snapshots(0);
        let pending = Entry { word: 17, owed: true, lasts: Lasts::Textures, own: Own::None };
        assert!(built.write_entry(0, 0, [1; 4], &pending));
        built.owe();
        assert_eq!((built.words[65], built.at[65]), (17, 1));
        assert!(built.owes(65) && !built.owes(0));
        assert_eq!(built.records.capacity(), 0);

        // A transient fill can resolve to the same slot with different work.
        built.prepare_snapshots(1);
        let ready = Entry { word: 17, owed: false, lasts: Lasts::List, own: Own::Place };
        assert!(!built.write_entry(0, 1, [2; 4], &ready));
        built.owe();
        assert!(!built.owes(65));
        assert_eq!(Lasts::of(built.entries[0]), Lasts::List);
        assert_eq!(built.records[0], [2; 4]);

        built.prepare_snapshots(0);
        let replacement = Entry { word: 19, ..pending };
        assert!(built.write_entry(0, 0, [3; 4], &replacement));
        built.owe();
        assert_eq!(built.words[65], 19);
        assert!(built.owes(65));
        assert!(built.records.is_empty());
    }

    #[test]
    fn forgetting_a_heap_drops_only_that_heaps_picks() {
        let (gone, kept) = (usize::MAX - 1, usize::MAX - 2);
        {
            let mut guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
            let picks = guard.get_or_insert_with(Default::default);
            picks.insert(gone, Picks::default());
            picks.insert(kept, Picks::default());
        }

        forget_heap_at(gone);

        let guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = guard.as_ref().expect("the cache is made");
        assert!(!picks.contains_key(&gone), "the destroyed heap's picks must go");
        assert!(picks.contains_key(&kept), "another heap's picks must stay");
        drop(guard);
        forget_heap_at(kept);
    }

    #[test]
    fn standing_byte_views_respect_slot_and_read_masks() {
        let mut named = [None; 64];
        named[63] = Some(ResourceType::Srv);
        let reads = Reads { named: &named, bits: &[1 << 63], picks: &[64], slot_bits: None };
        assert!(!reads.needs_byte_views(&[]));
        assert!(reads.needs_byte_views(&[127]));
        assert!(!Reads { slot_bits: Some(&[]), ..reads }.needs_byte_views(&[63, 64]));

        let slots = Reads { slot_bits: Some(&[1 << 63, 3]), ..reads };
        assert!(slots.needs_byte_views(&[63]));
        assert!(slots.needs_byte_views(&[64]));
        assert!(!Reads { slot_bits: Some(&[1, 2]), ..reads }.needs_byte_views(&[63, 64]));
        assert!(!slots.needs_byte_views(&[65, 128]));
    }

    #[test]
    fn upload_refusal_leaves_root_uav_vacant_and_an_ordinary_null_cached() {
        let mut slots = crate::host::FastMap::default();
        let address = Some(0x20000);
        let failed = root_uav_slot(&mut slots, 7, address, |_| Err(UploadUnavailable), |_| panic!("took a slot"));
        assert!(failed.is_none());
        assert!(slots.is_empty());

        let retry = root_uav_slot(&mut slots, 7, address, |_| Ok(None), |view| {
            assert!(view.is_none());
            Some(42)
        });
        assert!(matches!(retry, Some((42, None))));
        let hit = root_uav_slot(&mut slots, 7, address, |_| panic!("resolved again"), |_| panic!("made again"));
        assert!(matches!(hit, Some((42, None))));
        let unset = root_uav_slot(&mut slots, 7, None, |_| panic!("unset address"), |_| Some(43));
        assert!(matches!(unset, Some((43, None))));
    }

    #[test]
    fn upload_refusal_does_not_supply_zero_bias() {
        let roots = [Root::View(0x20004, 0)];
        assert!(view_bias(&roots, &[], 0, |_| Err(UploadUnavailable)).is_err());
        assert_eq!(view_bias(&roots, &[], 0, |_| Ok(None)).unwrap(), 0);
        assert_eq!(view_bias(&roots, &[], 0, |_| Ok(Some(4))).unwrap(), 4);
        assert_eq!(view_bias(&roots, &[], 1, |_| panic!("unset view")).unwrap(), 0);
    }

    #[test]
    fn upload_refusal_only_blocks_stages_that_read_the_missing_slot() {
        // A scratch CBV already owns the last dynamic slot. A staged UAV
        // still owes a read. Neither depends on the missing middle SRV.
        let mut built = Built {
            made: true,
            words: vec![17, 0, 23],
            entries: vec![0, 1, 2],
            at: vec![1, 2, 3],
            ..Built::default()
        };
        built.reset_owing();
        let scratch = Entry { word: 17, owed: false, lasts: Lasts::List, own: Own::Place };
        let missing = Entry::unavailable(false, 0).unwrap();
        let uav = Entry { word: 23, owed: true, lasts: Lasts::Buffers, own: Own::None };
        built.write_entry(0, 0, [2; 4], &scratch);
        built.write_entry(1, 0, [3; 4], &missing);
        built.write_entry(2, 0, [4; 4], &uav);
        let mut mask = 0;
        built.note_owed(1, missing.owed, missing.lasts, &mut mask);
        built.note_owed(2, uav.owed, uav.lasts, &mut mask);
        let first = Reads { named: &[], bits: &[1], picks: &[], slot_bits: None };
        let second = Reads { bits: &[2], ..first };
        let selected = Reads { picks: &[1], ..first };
        assert_eq!(built.words, [17, 0, 23]);
        assert!(built.ready_for(first));
        assert!(!built.ready_for(second));
        assert!(!built.ready_for(selected));
        assert!(Entry::unavailable(true, 0).is_none());
        assert!(Own::of(built.entries[1]) == Own::Deferred);
        assert!(Own::of(built.entries[2]) != Own::Deferred);
        // A moved staged slot or a matching carried record cannot require
        // another dynamic slot for the unread descriptor.
        let kept = Some((Own::of(built.entries[1]), built.words[1]));
        let retaken = Entry::keep_deferred(false, kept).unwrap();
        assert!(retaken.owed && retaken.word == 0);
        assert_eq!(walked(built.entries[1], &retaken), built.entries[1]);
        assert!(Entry::keep_deferred(true, kept).is_none());
        assert!(Entry::keep_deferred(false, Some((Own::None, 0))).is_none());
        assert!(Entry::keep_deferred(false, None).is_none());
        let original = built.entries.clone();
        let recovered = Entry { word: 19, owed: false, lasts: Lasts::List, own: Own::None };
        assert!(built.resolve_deferred(1, 1, &recovered));
        assert!(built.made && built.ready_for(second) && built.ready_for(selected));
        assert_eq!(built.words, [17, 19, 23]);
        assert_eq!(built.entries[0], original[0]);
        assert_eq!(built.entries[2], original[2]);
        assert!(built.owes(2) && !built.owes(1));
        assert_eq!(built.owed, 1);
    }

    #[test]
    fn upload_refusal_discards_partial_retake_and_restores_unused_slots() {
        let mut state = State::default();
        state.singles = SingleSlots { heap: 7, remaining: 12..14 };
        state.list_views.insert((7, 1), 11);
        state.byte_views.insert((8, [1; 4], 0), 12);
        let mut built = Built { made: true, words: vec![11], ..Built::default() };
        for prior in [false, true] {
            built.prior = prior;
            let result = state.try_stand(&mut built, |state, built| {
                let slot = state.singles.take(7)?;
                assert_eq!(slot, 12);
                built.words[0] = slot;
                state.list_views.insert((7, 0), slot);
                // Fail after a refill on an unregistered synthetic heap.
                assert_eq!(state.singles.take(7), Some(13));
                state.dynamic.push((7, 30, SINGLES_AT_ONCE));
                state.singles = SingleSlots { heap: 7, remaining: 31..30 + SINGLES_AT_ONCE };
                state.list_views.insert((7, 2), 30);
                state.last_list_view = (7, 2, 30);
                None
            });
            assert!(result.is_none());
            assert!(!built.made && !built.prior);
            assert!(state.dynamic.is_empty());
            assert!(!state.has_list_view(7, 2));
            assert_eq!(state.list_views.len(), 1);
            assert_eq!(state.list_views[&(7, 1)], 11);
            assert_eq!(state.byte_views[&(8, [1; 4], 0)], 12);
        }
        let result = state.try_table_slots(|state| {
            let slot = state.singles.take(7)?;
            state.byte_views.insert((7, [2; 4], 0), slot);
            None
        });
        assert!(result.is_none());
        assert!(!state.byte_views.contains_key(&(7, [2; 4], 0)));
        state.try_table_slots(|state| {
            let slot = state.singles.take(7)?;
            state.byte_views.insert((7, [2; 4], 0), slot);
            Some(())
        }).unwrap();
        assert_eq!(state.byte_views[&(7, [2; 4], 0)], 12);
        assert_eq!(state.singles.take(7), Some(13));
    }

    #[test]
    fn refused_single_returns_to_the_batch_it_came_from() {
        let mut state = State::default();
        state.singles = SingleSlots { heap: 7, remaining: 12..13 };
        state.bundle_slots = SingleSlots { heap: 7, remaining: 41..43 };
        let slot = state.singles.take(7).unwrap();
        assert!(state.finish_held_view(7, slot, Err(UploadUnavailable)).is_err());
        assert_eq!(state.singles.take(7), Some(12));
        assert_eq!(state.singles.take(7), None);
        for _ in 0..3 {
            let slot = state.bundle_slots.run(7, 1).unwrap();
            assert_eq!(slot, 41);
            assert!(state.finish_held_view(7, slot, Err(UploadUnavailable)).is_err());
            assert_eq!(state.singles.remaining, 13..13);
        }
        assert_eq!(state.bundle_slots.run(7, 2), Some(41));
    }

    #[test]
    fn adjacent_batches_never_reissue_a_published_slot_on_refusal() {
        let mut state = State::default();
        state.singles = SingleSlots { heap: 7, remaining: 12..13 };
        state.bundle_slots = SingleSlots { heap: 7, remaining: 13..15 };
        let published = state.singles.take(7).unwrap();
        assert!(state.finish_held_view(7, published, Ok((None, HeldViewKind::Placeholder))).is_ok());
        assert_eq!(state.singles.take(7), None);
        let refused = state.bundle_slots.run(7, 1).unwrap();
        assert!(state.finish_held_view(7, refused, Err(UploadUnavailable)).is_err());
        assert_eq!(state.singles.remaining, 13..13);
        assert_eq!(state.bundle_slots.run(7, 2), Some(13));

        // The same numeric cursor on another heap must never match.
        state.singles = SingleSlots { heap: 8, remaining: 16..18 };
        state.bundle_slots = SingleSlots { heap: 7, remaining: 15..16 };
        let refused = state.bundle_slots.run(7, 1).unwrap();
        assert!(state.finish_held_view(7, refused, Err(UploadUnavailable)).is_err());
        assert_eq!(state.singles.remaining, 16..18);
        assert_eq!(state.bundle_slots.remaining, 15..16);
    }

    #[test]
    fn single_slots_are_taken_in_order_from_the_current_heap() {
        let mut slots = SingleSlots { heap: 4, remaining: 12..14 };
        assert_eq!(slots.take(4), Some(12));
        assert_eq!(slots.take(4), Some(13));
        assert_eq!(slots.take(4), None);
        let mut slots = SingleSlots { heap: 4, remaining: 14..16 };
        assert_eq!(slots.take(5), None);
        assert_eq!(slots.take(4), None);
    }

    #[test]
    fn fixed_function_state_equality_checks_exact_bits() {
        let vp1 = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let mut vp_neg_zero = vp1;
        vp_neg_zero.TopLeftX = -0.0;
        assert!(viewports_eq(&[vp1], &[vp1]));
        assert!(!viewports_eq(&[vp1], &[vp_neg_zero]));
        assert!(!viewports_eq(&[vp1], &[vp1, vp1]));

        let r1 = RECT { left: 0, top: 0, right: 1920, bottom: 1080 };
        let r2 = RECT { left: 0, top: 0, right: 1280, bottom: 720 };
        assert!(rects_eq(&[r1], &[r1]));
        assert!(!rects_eq(&[r1], &[r2]));

        assert!(f32_array_eq(&[0.0, 1.0], &[0.0, 1.0]));
        assert!(!f32_array_eq(&[0.0, 1.0], &[-0.0, 1.0]));
        assert!(f32_array_eq(&[f32::NAN, 1.0], &[f32::NAN, 1.0]));
    }

    #[test]
    fn promoted_scratch_addresses_expire_on_table_release_and_state_clear() {
        let mut state = State::default();
        for reset in [State::tables_done, State::clear] {
            state.cbv_gpu_cache.insert((0x1004, 64), 0x2000);
            state.fed_srv_pad_cache.insert((0x1004, 4, 16), 0x2100);
            reset(&mut state);
            assert!(state.cbv_gpu_cache.is_empty());
            assert!(state.fed_srv_pad_cache.is_empty());
        }
    }

    #[test]
    fn state_clear_and_replay_flags_behave_consistently() {
        let mut s = State::default();
        s.topology = 4;
        s.topology_set = true;
        s.host_topology = Some(4);
        s.host_pipeline = 0x1234;
        s.host_roots = [0x11, 0x22];
        s.host_heaps = [0x33, 0x44];

        s.mark_replay_needed(true);
        assert!(s.pending_replay);
        assert!(s.dirty_targets);
        assert_eq!(s.host_pipeline, 0);
        assert_eq!(s.host_roots, [0; 2]);
        assert_eq!(s.host_heaps, [0; 2]);
        assert_eq!(s.host_topology, None);
        assert!(s.topology_set);

        s.clear();
        assert!(s.pending_replay);
        assert!(!s.dirty_targets);
        assert!(!s.topology_set);
        assert_eq!(s.topology, 0);
    }

    #[test]
    fn convergence_reserves_only_the_space_needed_at_chunk_rollover() {
        let mut slab = PlaceSlab::default();
        let mut room = 1 << 20;
        let mut words = vec![0u32; room];
        // One short table and sixteen maximum-length tables. A slab refill
        // for the first copy would force another chunk for the rest.
        for len in [4, 16 * usize::from(u16::MAX)] {
            slab.place_with(
                1,
                PlaceRequest::Converge(len),
                |n| {
                    let offset = words.len() - room;
                    room = room.checked_sub(n.next_multiple_of(4))?;
                    Some(((), 1, offset as u64 * 4, words[offset..].as_mut_ptr()))
                },
                |_, _| Some(()),
            ).unwrap();
        }
        assert_eq!(room, 12);
    }

    #[test]
    fn place_slab_geometric_refills_alignment_isolation_and_oom_fallback() {
        assert_eq!(PlaceSlab::align_words(0), Some(4));
        assert_eq!(PlaceSlab::align_words(1), Some(4));
        assert_eq!(PlaceSlab::align_words(4), Some(4));
        assert_eq!(PlaceSlab::align_words(5), Some(8));
        assert_eq!(PlaceSlab::align_words(usize::MAX), None);

        struct MockArena {
            base: [*mut u32; 2],
            used: [usize; 2],
            calls: Vec<usize>,
        }
        impl MockArena {
            fn alloc(&mut self, words: usize, idx: usize) -> Option<(usize, usize, u64, *mut u32)> {
                self.calls.push(words);
                let aligned = words.max(1).next_multiple_of(4);
                let chunk = if idx == 0 { 0x1000usize } else { 0x2000usize };
                if self.used[idx] + aligned > 16384 {
                    return None;
                }
                let pos = self.used[idx];
                self.used[idx] += aligned;
                // SAFETY: `pos + aligned <= 16384` inside the live arena buffer.
                Some((chunk, chunk, pos as u64 * 4, unsafe { self.base[idx].add(pos) }))
            }
        }

        let mut arena0 = vec![0u32; 16384];
        let mut arena1 = vec![0u32; 16384];
        let mut mock = MockArena {
            base: [arena0.as_mut_ptr(), arena1.as_mut_ptr()],
            used: [0, 0],
            calls: Vec::new(),
        };
        let mut viewed_chunks = std::collections::HashSet::new();
        let mut slab = PlaceSlab::default();

        // First small request allocates a 256-word slab, then carves without extra allocs.
        let (c0, off0, p0) = slab
            .place_with(
                1,
                PlaceRequest::Table(5),
                |w| mock.alloc(w, 0),
                |c, buf| {
                    if viewed_chunks.contains(&c) {
                        return Some(());
                    }
                    buf?;
                    viewed_chunks.insert(c);
                    Some(())
                },
            )
            .unwrap();
        assert_eq!((c0, off0), (0x1000, 0));
        assert_eq!(mock.calls, [PLACE_SLAB_MIN_WORDS]);
        // SAFETY: `p0` has at least 5 words reserved in `arena0`.
        unsafe { std::slice::from_raw_parts_mut(p0, 5) }.copy_from_slice(&[11, 12, 13, 14, 15]);

        let (c1, off1, p1) = slab
            .place_with(
                1,
                PlaceRequest::Table(1),
                |w| mock.alloc(w, 0),
                |c, buf| {
                    if viewed_chunks.contains(&c) {
                        return Some(());
                    }
                    buf?;
                    viewed_chunks.insert(c);
                    Some(())
                },
            )
            .unwrap();
        assert_eq!((c1, off1), (0x1000, 32));
        assert_eq!(mock.calls.len(), 1, "in-slab carve must not call alloc");
        // SAFETY: `p1` has 4 words reserved at offset 32 bytes (word 8).
        unsafe { *p1 = 99 };
        assert_eq!(slab.active_for(1), (0x1000, PLACE_SLAB_MIN_WORDS - 12, 0x1000));

        // Oversized request (> slab_words / 2) goes direct without clobbering active slab,
        // and updates `latest_chunk` when placed in a newer chunk.
        let (c_big, off_big, _) = slab
            .place_with(
                1,
                PlaceRequest::Table(400),
                |w| mock.alloc(w, 1),
                |c, buf| {
                    if viewed_chunks.contains(&c) {
                        return Some(());
                    }
                    buf?;
                    viewed_chunks.insert(c);
                    Some(())
                },
            )
            .unwrap();
        assert_eq!((c_big, off_big), (0x2000, 0));
        assert_eq!(mock.calls, [PLACE_SLAB_MIN_WORDS, 400]);
        assert_eq!(slab.active_for(1), (0x1000, PLACE_SLAB_MIN_WORDS - 12, 0x2000));

        // Drain the rest of the first slab, then trigger geometric refills up to MAX.
        let rem = slab.active_for(1).1;
        let _ = slab
            .place_with(1, PlaceRequest::Table(rem), |w| mock.alloc(w, 0), |c, _| viewed_chunks.contains(&c).then_some(()))
            .unwrap();
        assert_eq!(slab.active_for(1).1, 0);

        for expected_slab in [512usize, 1024, PLACE_SLAB_MAX_WORDS, PLACE_SLAB_MAX_WORDS] {
            let before_calls = mock.calls.len();
            let _ = slab
                .place_with(1, PlaceRequest::Table(4), |w| mock.alloc(w, 0), |c, _| viewed_chunks.contains(&c).then_some(()))
                .unwrap();
            assert_eq!(mock.calls[before_calls], expected_slab);
            slab.retire();
            assert_eq!(slab.active_for(1), (0, 0, 0x1000));
        }

        // Heap switch (`view(chunk, None) == None`) refuses to reuse unviewed slab and allocates with buffer.
        let _ = slab
            .place_with(1, PlaceRequest::Table(4), |w| mock.alloc(w, 0), |c, _| viewed_chunks.contains(&c).then_some(()))
            .unwrap();
        let mut heap2_views = std::collections::HashSet::new();
        let before_calls = mock.calls.len();
        let (c_h2, _, _) = slab
            .place_with(
                1,
                PlaceRequest::Table(4),
                |w| mock.alloc(w, 1),
                |c, buf| {
                    if heap2_views.contains(&c) {
                        return Some(());
                    }
                    buf?;
                    heap2_views.insert(c);
                    Some(())
                },
            )
            .unwrap();
        assert_eq!(c_h2, 0x2000);
        assert_eq!(mock.calls.len(), before_calls + 1);
        assert!(heap2_views.contains(&0x2000));

        // View creation failure leaves slab uncorrupted.
        let snapshot_before = slab.active_for(1);
        let failed = slab.place_with(
            1,
            PlaceRequest::Table(2000),
            |w| mock.alloc(w, 1),
            |_c, _buf| None,
        );
        assert!(failed.is_none());
        assert_eq!(slab.active_for(1), snapshot_before);

        // Slab OOM falls back to exact `alloc(n)` cleanly.
        let mut oom_requests = Vec::new();
        let fell_back = slab.place_with(
            2,
            PlaceRequest::Table(12),
            |w| {
                oom_requests.push(w);
                if w == PLACE_SLAB_MIN_WORDS {
                    None
                } else {
                    mock.alloc(w, 1)
                }
            },
            |c, _| viewed_chunks.contains(&c).then_some(()),
        );
        assert!(fell_back.is_some());
        assert_eq!(oom_requests, [PLACE_SLAB_MIN_WORDS, 12]);
        // New list resets refill progression and cannot reuse list 1's slab.
        assert_eq!(slab.next_slab_words(3), PLACE_SLAB_MIN_WORDS);
        assert_eq!(slab.active_for(1), (0, 0, 0));

        // Verify the carved writes landed at the exact non-overlapping offsets.
        assert_eq!(&arena0[0..5], &[11, 12, 13, 14, 15]);
        assert_eq!(arena0[8], 99);
    }

    #[test]
    fn choose_target_chunk_prefers_fitting_slab_then_latest_chunk_and_converges() {
        let mk = |slot, source, len, chunk, offset| Placed { slot, source, len, chunk, offset };

        // Single-chunk stage returns its chunk directly.
        let single = [mk(0, Source::Table(At::Slot(0)), 8, 10, 0), mk(1, Source::Table(At::Slot(1)), 12, 10, 32)];
        assert_eq!(choose_target_chunk(&single, false, 20, 100, true, 20), 10);

        // Multi-chunk with an active viewed slab in `starts` that fits `away` picks the slab chunk.
        let multi = [mk(0, Source::Table(At::Slot(0)), 8, 10, 0), mk(1, Source::Table(At::Slot(1)), 12, 20, 0)];
        assert_eq!(choose_target_chunk(&multi, false, 10, 12, true, 20), 10);
        // Unviewed or too-small slab falls through to `latest_chunk`.
        assert_eq!(choose_target_chunk(&multi, false, 10, 12, false, 20), 20);
        assert_eq!(choose_target_chunk(&multi, false, 10, 8, true, 20), 20);

        // Newer `latest_chunk` (30) not yet in `starts = [10, 20]` is targeted directly so
        // an active slab on 30 is preserved and both tables converge in one round.
        assert_eq!(choose_target_chunk(&multi, false, 30, 64, true, 30), 30);

        // Without slab or `latest_chunk`, prefer `Source::Own`, else chunk with most words.
        let with_own = [mk(0, Source::Table(At::Slot(0)), 24, 10, 0), mk(1, Source::Own(0), 4, 20, 0)];
        assert_eq!(choose_target_chunk(&with_own, true, 0, 0, false, 0), 20);
        assert_eq!(choose_target_chunk(&with_own, false, 0, 0, false, 0), 10);

        // End-to-end 3-round convergence simulation with an older slab retired before copying.
        let mut backing = vec![0u32; 1024];
        let base = backing.as_mut_ptr();
        let mut cursor = 0usize;
        let mut slab = PlaceSlab::default();
        // Install an older slab on chunk 10 with only 4 words left, while `latest_chunk` is 20.
        slab.install(7, 10, 0, base, 8, 4);
        slab.note_direct(7, 20);
        let mut starts = [
            mk(0, Source::Own(0), 6, 10, 0),
            mk(1, Source::Own(6), 10, 20, 0),
        ];
        let src_words: [u32; 16] = std::array::from_fn(|i| i as u32 + 1);
        let (slab_chunk, slab_rem, latest_chunk) = slab.active_for(7);
        let mut target = choose_target_chunk(&starts, true, slab_chunk, slab_rem, true, latest_chunk);
        assert_eq!(target, 20);
        let mut rounds = 0;
        for _ in 0..3 {
            let away: usize = starts.iter().filter(|p| p.chunk != target).map(|p| p.len).sum();
            if away == 0 {
                break;
            }
            rounds += 1;
            if slab.list == 7 && slab.chunk != target {
                slab.retire();
            }
            let (chunk, offset, to) = slab
                .place_with(
                    7,
                    PlaceRequest::Converge(away),
                    |w| {
                        let aligned = w.max(1).next_multiple_of(4);
                        let pos = cursor;
                        cursor += aligned;
                        // SAFETY: `cursor <= 1024` within `backing`.
                        Some((20usize, 20usize, pos as u64 * 4, unsafe { base.add(pos) }))
                    },
                    |_, _| Some(()),
                )
                .unwrap();
            let mut at = 0;
            for p in starts.iter_mut().filter(|p| p.chunk != target) {
                let Source::Own(start) = p.source else { unreachable!() };
                // SAFETY: `away` words reserved at `to`.
                unsafe { std::ptr::copy_nonoverlapping(src_words[start..].as_ptr(), to.add(at), p.len) };
                (p.chunk, p.offset) = (chunk, offset + at as u64 * 4);
                at += p.len;
            }
            target = chunk;
        }
        assert_eq!(rounds, 1);
        assert!(starts.iter().all(|p| p.chunk == 20));
        let word_off = (starts[0].offset / 4) as usize;
        assert_eq!(&backing[word_off..word_off + 6], &[1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn set_table_noted_preserves_prior_and_resets_clears_slab_and_views() {
        let mut s = State::default();
        s.set_table_noted(false, 0, 0x1000, Some(0xAAA0));
        assert!(!s.table_slots[0][0].built.prior);
        assert!(!s.table_slots[0][0].built.made);
        assert_eq!(s.table_slots[0][0].described, Described::Transient(0xAAA0));

        // Simulate a completed transient build at slot 0.
        s.table_slots[0][0].built.made = true;
        s.table_slots[0][0].built.layout = 0xAAA0;

        // First transient rebind captures `prior = true`; redundant second rebind keeps it.
        s.set_table_noted(false, 0, 0x2000, Some(0xAAA0));
        assert!(s.table_slots[0][0].built.prior);
        assert!(!s.table_slots[0][0].built.made);
        s.set_table_noted(false, 0, 0x3000, Some(0xAAA0));
        assert!(s.table_slots[0][0].built.prior);

        // Intervening unfilled bind followed by a new transient fill still preserves `prior`.
        s.set_table_noted(false, 0, 0x4000, None);
        assert!(s.table_slots[0][0].built.prior);
        s.set_table_noted(false, 0, 0x5000, Some(0xAAA0));
        assert!(s.table_slots[0][0].built.prior);
        assert_eq!(s.table_slots[0][0].described, Described::Transient(0xAAA0));

        // After a failed stand consumes `prior` without setting `made`, `prior` stays false.
        s.table_slots[0][0].built.prior = false;
        s.table_slots[0][0].built.made = false;
        s.set_table_noted(false, 0, 0x6000, Some(0xAAA0));
        assert!(!s.table_slots[0][0].built.prior);

        // `has_list_view` never confuses chunk 0 (`null_constants`) with a scratch chunk view.
        let heap_key = 0xDEADusize;
        s.list_views.insert((heap_key, 0), 7);
        assert!(!s.has_list_view(heap_key, 0));
        s.list_views.insert((heap_key, 0xBEEF), 42);
        assert!(s.has_list_view(heap_key, 0xBEEF));
        assert_eq!(s.last_list_view, (heap_key, 0xBEEF, 42));
        assert!(!s.has_list_view(heap_key + 1, 0xBEEF));

        // `tables_done()` clears slab, list_views, own_table_cache, and SlotTable prior/made.
        s.table_slots[0][0].built.prior = true;
        s.own_table_cache.insert((0xBEEF, 0, 1), (0xBEEF, 64, 8));
        s.place_slab.note_direct(9, 0xBEEF);
        s.tables_done();
        assert!(!s.table_slots[0][0].built.prior);
        assert!(s.list_views.is_empty());
        assert!(s.own_table_cache.is_empty());
        assert_eq!(s.last_list_view, (0, 0, 0));
        assert_eq!(s.place_slab.active_for(9), (0, 0, 0));
    }
}

#[cfg(test)]
mod picks_tests {
    use std::sync::Arc;

    use super::{Mirrored, Picked, Picks, View};

    fn snap_sorted(picks: &mut Picks<u32>) -> Vec<(u32, u64, u64)> {
        let mut out: Vec<(u32, u64, u64)> =
            picks.published_spans().iter().map(|(s, from, to)| (**s, *from, *to)).collect();
        out.sort_unstable();
        out
    }

    fn expected_from_slots(picks: &Picks<u32>) -> Vec<(u32, u64, u64)> {
        let mut by_id: std::collections::BTreeMap<u32, (u64, u64)> = Default::default();
        for picked in picks.slots.values() {
            if let Some((shadow, from, to)) = &picked.copy {
                by_id
                    .entry(**shadow)
                    .and_modify(|(min_f, max_t)| {
                        *min_f = (*min_f).min(*from);
                        *max_t = (*max_t).max(*to);
                    })
                    .or_insert((*from, *to));
            }
        }
        by_id.into_iter().map(|(id, (f, t))| (id, f, t)).collect()
    }

    #[test]
    fn joined_reuses_change_storage_and_keeps_gaps() {
        let changes = vec![
            (20, u64::MAX),
            (8, 10),
            (0, 4),
            (1, 2),
            (4, 8),
            (0, 4),
            (19, 21),
        ];
        let storage = changes.as_ptr();
        let joined = super::joined(changes);
        assert_eq!(joined, [(0, 10), (19, u64::MAX)]);
        assert_eq!(joined.as_ptr(), storage);
    }

    #[test]
    fn bucketed_changes_match_a_full_scan_without_duplicate_slots() {
        let b = 1u64 << super::WATCH_BUCKET_SHIFT;
        let points = [0, 1, b - 3, b - 1, b, b + 2, b + 4, 2 * b + 1, 4 * b, 4 * b + 1, u64::MAX - 1, u64::MAX];
        let mut picks = Picks::<()>::default();
        let mut watches = Vec::new();
        for (i, &from) in points.iter().enumerate() {
            for &to in &points[i + 1..] {
                watches.push((from, to));
            }
        }
        watches.push((b - 1, b + 2));
        for (slot, &watch) in watches.iter().enumerate() {
            picks.update(slot as u32, Some(Picked { copy: None, watch, entry: None }));
        }

        // Each subset of the intervals between the endpoints is one pass.
        for mask in 0..1usize << (points.len() - 1) {
            let changes = super::joined(
                points.windows(2)
                    .enumerate()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(_, w)| (w[0], w[1]))
                    .collect(),
            );
            let mut slots = vec![u32::MAX];
            picks.slots_meeting(&changes, &mut slots);
            let mut expected = vec![u32::MAX];
            for (slot, &(a, b)) in watches.iter().enumerate() {
                if changes.iter().any(|&(from, to)| a < to && b > from) {
                    expected.push(slot as u32);
                }
            }
            slots[1..].sort_unstable();
            assert_eq!(slots, expected, "changes {changes:?}");
        }
    }

    #[test]
    fn spatial_watches_cover_boundaries_and_keep_shared_ranges_until_the_last_slot() {
        let mut picks = Picks::<()>::default();
        let bucket = 1 << super::WATCH_BUCKET_SHIFT;
        let across = (bucket - 8, bucket + 8);
        for (slot, watch) in [(0, across), (1, across), (2, (0, super::WATCH_LARGE + 1)), (3, (bucket + 8, bucket + 16))] {
            picks.update(slot, Some(Picked { copy: None, watch, entry: None }));
        }

        let mut matching = Vec::new();
        picks.slots_meeting(&[(bucket - 3, bucket - 2), (bucket, bucket + 8)], &mut matching);
        matching.sort_unstable();
        assert_eq!(matching, [0, 1, 2]);

        picks.update(0, None);
        matching.clear();
        picks.slots_meeting(&[(bucket, bucket + 1)], &mut matching);
        matching.sort_unstable();
        assert_eq!(matching, [1, 2]);

        picks.update(1, None);
        picks.update(2, None);
        matching.clear();
        picks.slots_meeting(&[(bucket - 3, bucket + 8)], &mut matching);
        assert!(matching.is_empty());
        assert!(picks.large_watches.is_empty());
        assert_eq!(picks.by_bucket.len(), 1);
    }

    #[test]
    fn watch_slots_preserve_order_and_release_the_tree_after_sharing() {
        use super::WatchSlots;

        let mut slots = WatchSlots::new(u32::MAX);
        let mut expected = std::collections::BTreeSet::from([u32::MAX]);
        let mut out = Vec::new();
        // Visit every ID twice, including duplicates at the promotion thresholds.
        for i in 0..80 {
            let slot = i * 37 % 80;
            slots.insert(slot);
            slots.insert(slot);
            expected.insert(slot);
            out.clear();
            slots.append_to(&mut out);
            assert!(out.iter().copied().eq(expected.iter().copied()));
            match expected.len() {
                ..=7 => assert!(matches!(slots, WatchSlots::Inline { .. })),
                8..=64 => assert!(matches!(slots, WatchSlots::Shared(_))),
                _ => assert!(matches!(slots, WatchSlots::Tree(_))),
            }
        }
        for slot in 0..80 {
            assert!(!slots.remove(slot));
            assert!(!slots.remove(slot));
            expected.remove(&slot);
            out.clear();
            slots.append_to(&mut out);
            assert!(out.iter().copied().eq(expected.iter().copied()));
        }
        assert!(matches!(slots, WatchSlots::Inline { .. }));
        assert!(slots.remove(u32::MAX));
        out.clear();
        slots.append_to(&mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn changed_watches_match_a_full_scan_while_slots_move_between_ranges() {
        let mut picks = Picks::<()>::default();
        let edge = 1 << super::WATCH_BUCKET_SHIFT;
        let ranges = [
            (0, 32),
            (edge - 8, edge + 8),
            (edge, edge + 16),
            (4, super::WATCH_LARGE + 5),
        ];
        let mut expected = [None; 80];
        let mut found = Vec::new();
        for round in 0..5 {
            for i in 0..expected.len() {
                let slot = i * 17 % expected.len();
                let next = match round {
                    0 => Some(ranges[0]),
                    1 | 3 => Some(ranges[(slot + round) % ranges.len()]),
                    2 if slot < 4 => expected[slot],
                    _ => None,
                };
                expected[slot] = next;
                picks.update(slot as u32, next.map(|watch| Picked { copy: None, watch, entry: None }));

                for changes in [
                    &[(0, 4)][..],
                    &[(edge, edge + 1)],
                    &[(7, 16), (edge - 1, edge + 16)],
                ] {
                    let wanted: Vec<_> = expected
                        .iter()
                        .enumerate()
                        .filter_map(|(id, watch)| {
                            watch
                                .filter(|&(a, b)| changes.iter().any(|&(l, r)| a < r && l < b))
                                .map(|_| id as u32)
                        })
                        .collect();
                    found.clear();
                    picks.slots_meeting(changes, &mut found);
                    found.sort_unstable();
                    assert_eq!(found, wanted);
                }
            }
        }
        assert!(picks.by_watch.is_empty());
        assert!(picks.by_bucket.is_empty());
        assert!(picks.large_watches.is_empty());
    }

    #[test]
    fn held_pick_keeps_its_span_and_skips_the_sweep_until_drain() {
        let mut picks = Picks::<u32>::default();
        picks.update(7, Some(Picked { copy: Some((Arc::new(1), 100, 200)), watch: (80, 256), entry: Some(3) }));
        let spans = picks.published_spans();
        for _ in 0..3 {
            picks.refresh(7, Mirrored::Held, |_, _| panic!("a held slot must skip inspection"));
            assert!(Arc::ptr_eq(&spans, &picks.published_spans()));
            assert_eq!(picks.views, 1);
            assert!(picks.by_entry.contains(&(3, 7)));
            let mut matching = Vec::new();
            picks.slots_meeting(&[(80, 81)], &mut matching);
            assert_eq!(matching, [7]);
        }

        picks.refresh(7, Mirrored::Resolved(None), |_, view| {
            assert!(view.is_none());
            None
        });
        assert_eq!(picks.views, 0);
        assert!(picks.slots.is_empty());
        assert!(picks.by_entry.is_empty());
        assert!(picks.by_watch.is_empty());
        assert!(picks.by_bucket.is_empty());
        assert!(picks.published_spans().is_empty());
    }

    #[test]
    fn held_pick_replaced_when_slot_reused_before_next_pass() {
        let mut picks = Picks::<u32>::default();
        picks.update(7, Some(Picked { copy: Some((Arc::new(1), 100, 200)), watch: (80, 256), entry: Some(3) }));
        picks.refresh(7, Mirrored::Held, |_, _| panic!("a held slot must skip inspection"));
        // The drain and the following write can name the same slot in a single batch.
        picks.refresh(7, Mirrored::Resolved(Some(View::Constant(512, 64))), |_, view| {
            assert!(view.is_some());
            Some(Picked { copy: Some((Arc::new(2), 512, 576)), watch: (512, 576), entry: Some(4) })
        });
        assert_eq!(snap_sorted(&mut picks), [(2, 512, 576)]);
        assert!(!picks.by_entry.contains(&(3, 7)));
        assert!(picks.by_entry.contains(&(4, 7)));
        assert!(!picks.by_watch.contains_key(&(80, 256)));
    }

    #[test]
    fn picks_cached_spans_skip_rebuild_on_unchanged_and_interior_updates() {
        let mut picks = Picks::<u32>::default();
        let a = Arc::new(1u32);
        let b = Arc::new(2u32);

        picks.update(0, Some(Picked { copy: Some((a.clone(), 100, 500)), watch: (100, 500), entry: Some(10) }));
        picks.update(1, Some(Picked { copy: Some((a.clone(), 200, 400)), watch: (200, 400), entry: Some(11) }));
        picks.update(2, Some(Picked { copy: Some((b.clone(), 0, 64)), watch: (0, 64), entry: None }));

        let first = picks.published_spans();
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500), (2, 0, 64)]);

        picks.update(0, Some(Picked { copy: Some((a.clone(), 100, 500)), watch: (100, 500), entry: Some(10) }));
        picks.update(99, None);
        let second = picks.published_spans();
        assert!(Arc::ptr_eq(&first, &second));

        picks.update(1, Some(Picked { copy: Some((a.clone(), 250, 350)), watch: (250, 350), entry: Some(11) }));
        let third = picks.published_spans();
        assert!(Arc::ptr_eq(&first, &third));
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));

        picks.update(1, Some(Picked { copy: Some((a.clone(), 50, 600)), watch: (50, 600), entry: Some(11) }));
        let fourth = picks.published_spans();
        assert!(!Arc::ptr_eq(&first, &fourth));
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 50, 600), (2, 0, 64)]);

        picks.update(1, None);
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500), (2, 0, 64)]);

        picks.update(2, None);
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500)]);
        assert_eq!(picks.views, 1);

        picks.update(0, None);
        assert_eq!(snap_sorted(&mut picks), Vec::<(u32, u64, u64)>::new());
        assert_eq!(picks.views, 0);
        assert!(picks.by_entry.is_empty());
        assert!(picks.by_watch.is_empty());
        assert!(picks.by_bucket.is_empty());
        assert!(picks.large_watches.is_empty());
    }

    #[test]
    fn picks_cached_spans_match_recomputation_across_churn() {
        let mut picks = Picks::<u32>::default();
        let copies: Vec<Arc<u32>> = (0..8u32).map(Arc::new).collect();
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state >> 32
        };

        for _ in 0..2_000 {
            let slot = (next() % 64) as u32;
            let op = next() % 5;
            let now = if op == 0 {
                None
            } else if op == 1 {
                Some(Picked { copy: None, watch: (0x1000, 0x2000), entry: Some(slot % 16) })
            } else {
                let c = &copies[(next() % copies.len() as u64) as usize];
                let from = (next() % 16) * 64;
                let len = ((next() % 16) + 1) * 64;
                Some(Picked {
                    copy: Some((c.clone(), from, from + len)),
                    watch: (from, from + len),
                    entry: (next() % 2 == 0).then_some(slot % 16),
                })
            };
            picks.update(slot, now);
            assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        }
    }

    #[test]
    fn invalidating_spans_releases_the_cache_reference_but_preserves_active_readers() {
        let mut picks = Picks::<u32>::default();
        let copy = Arc::new(1);
        let weak = Arc::downgrade(&copy);
        picks.update(0, Some(Picked { copy: Some((copy, 10, 20)), watch: (10, 20), entry: None }));

        let reader = picks.published_spans();
        picks.update(0, None);
        assert_eq!(*reader[0].0, 1);
        drop(reader);
        assert_eq!(weak.strong_count(), 0, "the invalidated cache still owns the removed copy");
    }
}

#[cfg(test)]
mod lasts_tests {
    use super::{
        BUILT_KEEP_BYTES, BUILT_POOL_BUDGET_BYTES, BUILT_POOL_MOST, Built, BuiltPool, Counts, LASTS_SHIFT, Lasts, OWED,
    };

    #[test]
    fn lasts_and_dirty_mask_separate_buffers_textures_and_openings() {
        let mut built = Built::default();
        built.words.resize(4, 0);
        built.entries = vec![
            0 | ((Lasts::Buffers as u32) << LASTS_SHIFT),
            1 | ((Lasts::List as u32) << LASTS_SHIFT),
            2 | OWED | ((Lasts::Opening as u32) << LASTS_SHIFT),
        ];
        built.owe();
        assert_eq!(built.owed, 1);
        assert!(built.owes(2));
        assert_eq!(
            built.lasts_mask,
            (1 << (Lasts::Buffers as u8)) | (1 << (Lasts::List as u8)) | (1 << (Lasts::Opening as u8))
        );

        let base = Counts { moved: 1, buffers: 10, textures: 20, objects: 30 };
        let tex_only = Counts { moved: 1, buffers: 10, textures: 21, objects: 30 };
        let buf_changed = Counts { moved: 1, buffers: 11, textures: 20, objects: 30 };
        assert_eq!(built.lasts_mask & base.dirty_mask(tex_only), 0);
        assert_ne!(built.lasts_mask & base.dirty_mask(buf_changed), 0);
        assert_eq!(Lasts::of((Lasts::Textures as u32) << LASTS_SHIFT), Lasts::Textures);
    }

    #[test]
    fn only_transient_tables_retain_snapshots() {
        let mut built = Built::default();
        built.entries.resize(128, 0);
        built.prepare_snapshots(0);
        assert_eq!(built.records.capacity(), 0);
        built.prepare_snapshots(1);
        assert_eq!(built.records.len(), 128);
        built.records[0] = [42; 4];
        built.prepare_snapshots(0);
        assert!(built.records.is_empty());
        built.prepare_snapshots(1);
        assert_eq!(built.records[0], [0; 4]);
    }

    #[test]
    fn built_pool_enforces_aggregate_budget() {
        let mut oversized = Box::new(Built::default());
        oversized.records.reserve(BUILT_KEEP_BYTES / std::mem::size_of::<[u64; 4]>() + 8);
        oversized.words.reserve(BUILT_KEEP_BYTES / std::mem::size_of::<u32>() + 8);
        oversized.reuse();
        assert!(oversized.retained_bytes() <= 9 * BUILT_KEEP_BYTES);

        let mut pool = BuiltPool::default();
        for _ in 0..64 {
            let mut b = Box::new(Built::default());
            b.entries.reserve(1024);
            b.words.reserve(1024);
            b.records.reserve(128);
            b.before.reserve(1024);
            b.owing.reserve(512);
            b.at.reserve(2048);
            b.found.reserve(512);
            b.bytes.reserve(512);
            b.before_bytes.reserve(512);
            pool.recycle(b);
        }

        assert!(pool.len() <= BUILT_POOL_MOST);
        assert!(pool.bytes() <= BUILT_POOL_BUDGET_BYTES);
        let actual: usize = pool.items.iter().map(|b| b.retained_bytes()).sum();
        assert_eq!(pool.bytes(), actual);

        while pool.len() > 0 {
            let _ = pool.take();
        }
        assert_eq!(pool.len(), 0);
        assert_eq!(pool.bytes(), 0);
    }

    #[test]
    fn incremental_owing_carry_and_dirty_mark_match_full_owe() {
        use super::{Entry, Own, walked};

        let assert_matches_owe = |built: &Built| {
            let mut expected = Built {
                entries: built.entries.clone(),
                words: built.words.clone(),
                ..Default::default()
            };
            expected.owe();
            assert_eq!(built.owed, expected.owed);
            assert_eq!(built.owing, expected.owing);
            assert_eq!(built.lasts_mask, expected.lasts_mask);
        };

        // 1. Fresh build across multiple 64-slot bitset words (slots 0, 63, 64, 129).
        let mut built = Built {
            entries: vec![0, 63, 64, 129],
            words: vec![0; 130],
            at: vec![0; 130],
            ..Default::default()
        };
        built.prepare_snapshots(1);
        built.reset_owing();
        let initial = [
            Entry { word: 10, owed: false, lasts: Lasts::Buffers, own: Own::None },
            Entry { word: 20, owed: true, lasts: Lasts::Textures, own: Own::None },
            Entry { word: 30, owed: false, lasts: Lasts::Opening, own: Own::None },
            Entry { word: 40, owed: false, lasts: Lasts::List, own: Own::Place },
        ];
        let mut lasts_mask = 0u8;
        for (i, entry) in initial.iter().enumerate() {
            let k = built.entries[i] & crate::tablefill::INDEX;
            assert!(built.write_entry(i, 1, [i as u64 + 1; 4], entry));
            built.note_owed(k, entry.owed, entry.lasts, &mut lasts_mask);
        }
        built.lasts_mask = lasts_mask;
        assert_matches_owe(&built);

        // 2. Standing `mark_dirty_owed` marks only matching non-owed classes without double counting.
        let dirty_buf_tex = (1u8 << (Lasts::Buffers as u8)) | (1u8 << (Lasts::Textures as u8));
        built.mark_dirty_owed(dirty_buf_tex);
        assert_matches_owe(&built);
        assert!(built.owes(0) && built.owes(63) && !built.owes(64) && !built.owes(129));
        // Repeating the same dirty mask is idempotent.
        built.mark_dirty_owed(dirty_buf_tex);
        assert_matches_owe(&built);

        // 3. Carry dirty and unchanged entries alongside a newly owed write.
        built.reset_owing();
        built.before = built.entries.clone();
        built.entries = vec![0, 63, 64, 129];
        built.found.clear();
        let dirty_open = (1u8 << (Lasts::Opening as u8)) & built.lasts_mask;
        let mut lasts_mask = 0u8;
        // Carry entries 0, 1, 2; rebuild entry 3 as newly owed.
        for i in 0..3 {
            let k = built.entries[i] & crate::tablefill::INDEX;
            let old = built.before[i];
            built.carry_entry(i, k, old, dirty_open, &mut lasts_mask);
        }
        assert!(built.found.is_empty(), "`found` stays empty until first non-carried entry");
        built.mark_found(129);
        assert_eq!(built.found.len(), built.words.len().div_ceil(64));
        assert_ne!(built.found[129 / 64] & (1 << (129 % 64)), 0);
        let rebuilt3 = Entry { word: 41, owed: true, lasts: Lasts::List, own: Own::None };
        assert!(built.write_entry(3, 1, [99; 4], &rebuilt3));
        built.note_owed(129, rebuilt3.owed, rebuilt3.lasts, &mut lasts_mask);
        built.lasts_mask = lasts_mask;
        assert_matches_owe(&built);
        assert!(built.owes(0) && built.owes(63) && built.owes(64) && built.owes(129));

        // 4. Rebuild one of two entries sharing a slot.
        built.before = vec![
            walked(5, &Entry { word: 1, owed: true, lasts: Lasts::Buffers, own: Own::None }),
            walked(5, &Entry { word: 2, owed: true, lasts: Lasts::Textures, own: Own::None }),
        ];
        built.entries = built.before.clone();
        built.words.resize(16, 0);
        built.words[5] = 2;
        built.at.resize(16, 0);
        built.reset_owing();
        built.entries = vec![5, 5];
        let mut lasts_mask = 0u8;
        // Carry entry 0 (stays OWED), rebuild entry 1 as !OWED with unchanged word.
        let old0 = built.before[0];
        built.carry_entry(0, 5, old0, 0, &mut lasts_mask);
        let ready1 = Entry { word: 2, owed: false, lasts: Lasts::List, own: Own::Place };
        assert!(!built.write_entry(1, 1, [7; 4], &ready1));
        built.note_owed(5, ready1.owed, ready1.lasts, &mut lasts_mask);
        built.lasts_mask = lasts_mask;
        assert_matches_owe(&built);
        assert_eq!(built.owed, 1);
        assert!(built.owes(5));

        // A standing read of the last entry cleared the shared bit. Carrying
        // both records unchanged must recover the first entry's pending work.
        built.owing[0] = 0;
        built.before = built.entries.clone();
        built.reset_owing();
        let mut mask = 0;
        for i in 0..2 {
            built.carry_entry(i, 5, built.before[i], 0, &mut mask);
        }
        built.lasts_mask = mask;
        assert_matches_owe(&built);
        assert!(built.owes(5));
    }
}

#[cfg(test)]
mod promoted_stage_cache_tests {
    use super::*;

    fn make_epoch() -> PromotedStageEpoch {
        PromotedStageEpoch {
            list_id: 10,
            refresh_epoch: 1,
            indirect_epoch: 2,
            stage_seq: 3,
            stage_moved: 4,
            texture_writes: 5,
            objects_emptied: 6,
            live_serial: 7,
            heap_key: 0xDEAD_BEEF,
        }
    }

    fn insert_entry(
        state: &mut State,
        stage_ptr: usize,
        pso_raw: usize,
        compute: bool,
        slot: u8,
        shifts: u32,
        srv_val: u64,
        cbv_val: u64,
    ) -> PromotedTableSnapshot {
        let roots = if compute { &state.compute } else { &state.graphics };
        let table_slots = &state.table_slots[usize::from(compute)];
        let snap = snapshot_table_slot(roots, table_slots, slot).expect("described table slot");
        let mut tables = [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES];
        tables[0] = snap;
        let cache = &mut state.promoted_stage_cache;
        let epoch = cache.epoch;
        let mut pending = PendingStage::new(epoch, tables, 1);
        pending.push(PromotedStageArg { value: srv_val, param: 1, kind: Arg::Srv }, true);
        pending.push(PromotedStageArg { value: cbv_val, param: 2, kind: Arg::Cbv }, true);
        assert!(cache.finish(&pending, shifts, stage_ptr, pso_raw, compute, epoch.texture_writes, epoch.stage_moved));
        snap
    }

    #[test]
    fn promoted_stage_cache_mru_replaces_lru_without_swapping() {
        let mut state = State::default();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        state.promoted_stage_cache.sync_epoch(make_epoch());
        let stage = 0x5000;
        let set = promoted_stage_set(stage);
        let lookup = |state: &mut State, pso| {
            state.promoted_stage_cache.lookup(stage, pso, false, &state.graphics, &state.table_slots[0])
        };
        let snap = insert_entry(&mut state, stage, 1, false, 0, 3, 11, 12);
        insert_entry(&mut state, stage, 2, false, 0, 4, 21, 22);
        assert_eq!(lookup(&mut state, 2), Some((set, 1)));
        assert_eq!(lookup(&mut state, 1), Some((set, 0)));
        insert_entry(&mut state, stage, 3, false, 0, 5, 31, 32);
        assert_eq!(lookup(&mut state, 2), None);
        assert_eq!(lookup(&mut state, 3), Some((set, 1)));
        assert_eq!(lookup(&mut state, 1), Some((set, 0)));
        let entry = state.promoted_stage_cache.entry(set, 0);
        assert_eq!(entry.promoted_srv_shifts, 3);
        assert_eq!(&entry.tables[..usize::from(entry.table_count)], &[snap]);
        assert_eq!(entry.srv_table_len, 1);
        assert_eq!(&entry.args[..usize::from(entry.total_len)], &[
            PromotedStageArg { value: 11, param: 1, kind: Arg::Srv },
            PromotedStageArg { value: 12, param: 2, kind: Arg::Cbv },
        ]);

        // Refresh the matching MRU way, even though the other way is LRU.
        insert_entry(&mut state, stage, 1, false, 0, 6, 41, 42);
        assert_eq!(lookup(&mut state, 1), Some((set, 0)));
        assert_eq!(state.promoted_stage_cache.entry(set, 0).args[0].value, 41);
        assert_eq!(lookup(&mut state, 3), Some((set, 1)));
    }

    #[test]
    fn promoted_stage_cache_hit_ping_pong_and_root_invalidation() {
        let mut state = State::default();
        let epoch = make_epoch();
        state.promoted_stage_cache.sync_epoch(epoch);

        // Undescribed table (Described::None) must never be snapshot/cached.
        state.set_table_noted(false, 0, 0x1000, None);
        assert!(snapshot_table_slot(&state.graphics, &state.table_slots[0], 0).is_none());

        // Transient fill A at 0x2000 -> insert & hit.
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0x3, 0xA000, 0xA100);

        let hit = state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .expect("hit for table A");
        let e = state.promoted_stage_cache.entry(hit.0, hit.1);
        assert_eq!(e.promoted_srv_shifts, 0x3);
        assert_eq!(e.args[0].value, 0xA000);
        assert_eq!(e.args[1].value, 0xA100);

        // Redundant set_table with same address and noted=None keeps the hit.
        state.set_table_noted(false, 0, 0x2000, None);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_some());

        // A fresh fill at a new address starts a new cache generation.
        state.set_table_noted(false, 0, 0x3000, Some(0xBB));
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_none());
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0x1, 0xB000, 0xB100);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_some());

        // Ring wrap: refilling the same address must also invalidate the binding.
        state.set_table_noted(false, 0, 0x3000, Some(0xBB));
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_none());

        // Re-insert for 0x3000, then overwrite root slot 0 with Root::View -> must miss!
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0x2, 0xB200, 0xB300);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_some());
        state.set_view(false, 0, 0x4000, 64);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_none());

        // Different pso_raw (ABA protection on stage_ptr) or compute flag must miss.
        state.set_table_noted(false, 0, 0x3000, Some(0xCC));
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0xC000, 0xC100);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9001, false, &state.graphics, &state.table_slots[0])
            .is_none());
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, true, &state.compute, &state.table_slots[1])
            .is_none());
    }

    fn hit(state: &mut State) -> bool {
        state.promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_some()
    }

    #[test]
    fn transient_fill_through_an_alias_invalidates_the_original_slot() {
        let mut state = State::default();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        state.promoted_stage_cache.sync_epoch(make_epoch());
        for compute in [false, true] {
            insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 1, 2);
            assert!(hit(&mut state));
            state.set_table_noted(compute, 3, 0x2000, Some(0xAA));
            assert!(!hit(&mut state));
        }
    }

    #[test]
    fn stage_move_between_stages_rejects_the_previous_binding() {
        let mut state = State::default();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        // Model an entry from just before the move without mutating the
        // global descriptor registry shared with other tests.
        let before = PromotedStageEpoch {
            stage_moved: crate::descriptor::stage::moved().wrapping_sub(1),
            ..make_epoch()
        };
        state.promoted_stage_cache.sync_epoch(before);
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 1, 2);
        assert!(hit(&mut state));
        let next = state.promoted_stage_cache.begin_stage(before);
        assert_ne!(next.stage_moved, before.stage_moved);
        assert!(!hit(&mut state));
    }

    const NULL_SRV: u64 = 0xD000;
    const REAL_SRV: u64 = 0xD040;

    /// One bind of stage 0x5000 on the same graphics list, in draw order:
    /// look up the cache, otherwise resolve every promoted view (sharing one
    /// steady flag, as a bundle does) and offer the result to the cache.
    /// `resolve` gives the bound handle and updates the shared steady flag.
    /// Returns the bound handle, whether it was replayed and whether the
    /// fresh resolution was inserted.
    fn bind(state: &mut State, resolve: impl FnOnce(&mut State, &mut bool) -> u64) -> (u64, bool, bool) {
        let epoch = make_epoch();
        state.promoted_stage_cache.sync_epoch(epoch);
        if let Some((set, way)) =
            state.promoted_stage_cache.lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        {
            return (state.promoted_stage_cache.entry(set, way).args[0].value, true, false);
        }
        let snap = snapshot_table_slot(&state.graphics, &state.table_slots[0], 0).expect("described table slot");
        let mut tables = [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES];
        tables[0] = snap;
        let mut pending = PendingStage::new(epoch, tables, 1);
        let mut steady = true;
        let value = resolve(state, &mut steady);
        pending.push(PromotedStageArg { value, param: 3, kind: Arg::Table }, steady);
        let inserted = state.promoted_stage_cache.finish(
            &pending,
            0,
            0x5000,
            0x9000,
            false,
            epoch.texture_writes,
            epoch.stage_moved,
        );
        (value, false, inserted)
    }

    /// Resolve a single view or a real bundle plan, substituting only the
    /// result of stage::take and the host slots for this device-free test.
    fn refused_then_published(views: u8, missed_at: u8, miss: crate::descriptor::stage::Got) {
        use crate::descriptor::stage::Got;
        let mut state = State::default();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        let bundle = crate::pipeline::host::BundlePlan {
            param: 3,
            count: views,
            entries: (0..views).map(|i| (i, 0xFF, 0, u32::from(i), 2)).collect(),
        };
        let resolve = |mut miss: Option<Got>, steady: &mut bool| {
            let published = miss.is_none();
            let mut entry = |_, i, _, steady: &mut bool| {
                let missed = if i == u32::from(missed_at) { miss.take() } else { None };
                let got = missed.unwrap_or_else(|| Got::Direct(View::Shader(1, None)));
                match promoted_take(got, steady)? {
                    PromotedTake::Null => Some((9, 0)),
                    PromotedTake::Direct(_) => Some((10, 0)),
                    PromotedTake::Staged(_) => unreachable!(),
                }
            };
            let slot = if views == 1 {
                entry(0, 0, 2, steady).unwrap().0
            } else {
                let mut slots = vec![u32::MAX; usize::from(views)];
                assert!(resolve_bundle_entries(&bundle, &mut slots, &mut 0, steady, entry));
                slots[usize::from(missed_at)]
            };
            assert_eq!(*steady, published);
            if slot == 9 { NULL_SRV } else { REAL_SRV }
        };
        assert_eq!(bind(&mut state, |_, steady| resolve(Some(miss), steady)), (NULL_SRV, false, false));
        assert_eq!(bind(&mut state, |_, steady| resolve(None, steady)), (REAL_SRV, false, true));
        assert_eq!(bind(&mut state, |_, _| panic!("a steady stage must be replayed")), (REAL_SRV, true, false));
    }

    #[test]
    fn refused_promoted_view_is_never_replayed_single() {
        use crate::descriptor::stage::Got;
        refused_then_published(1, 0, Got::Refused(View::Shader(1, None)));
        refused_then_published(1, 0, Got::Gone);
    }

    #[test]
    fn refused_promoted_view_is_never_replayed_bundled() {
        use crate::descriptor::stage::Got;
        for missed_at in 0..3 {
            refused_then_published(3, missed_at, Got::Refused(View::Shader(1, None)));
            refused_then_published(3, missed_at, Got::Gone);
        }
    }

    const HELD_KEY: (usize, u32, u32, u8) = (7, 21, 33, 2);

    // Use the list's real single-slot cursor and simulate the host's resource
    // holds by slot number so the tests don't need a device or a COM object.
    fn resolve_held(state: &mut State, steady: &mut bool, holds: &mut Vec<u32>, ready: bool) -> (u32, u32) {
        if let Some(hit) = state.cached_placeholder(HELD_KEY, steady) {
            return hit;
        }
        let slot = state.singles.take(HELD_KEY.0).unwrap();
        let (kind, resource) = HeldViewKind::resolve(&View::Shader(1, None), ready.then_some(slot), || slot);
        holds.push(resource);
        let binding = PromotedTableSlot { slot, bias: 0, steady: Some(Steady::Texture), texture_writes: 5 };
        state.bind_promoted_held(HELD_KEY, binding, kind, false, steady)
    }

    #[test]
    fn placeholder_reuses_one_slot_per_list() {
        let mut state = State::default();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        state.singles = SingleSlots { heap: 7, remaining: 9..15 };
        let mut holds = Vec::new();
        for _ in 0..3 {
            let result = bind(&mut state, |s, steady| {
                let (slot, bias) = resolve_held(s, steady, &mut holds, false);
                assert!(!*steady);
                assert_eq!(bias, 0);
                u64::from(slot)
            });
            assert_eq!(result, (9, false, false));
        }
        assert_eq!(holds, [9]);
        assert_eq!(state.singles.remaining, 10..15);
        assert!(state.table_srv_slot_cache.is_empty());
        assert!(state.promoted_stage_cache.sets.is_none());
    }

    #[test]
    fn placeholder_retries_when_published_or_moved() {
        use crate::descriptor::stage;
        let mut state = State::default();
        state.singles = SingleSlots { heap: 7, remaining: 9..15 };
        let mut holds = Vec::new();
        let moved = stage::moved();
        state.prepare_table_srv_cache((12, 4), 2, moved);
        let other = (7, 22, 33, 11);
        state.table_srv_slot_cache.insert(other, PromotedTableSlot::buffer(8, 4));
        let mut steady = true;
        assert_eq!(resolve_held(&mut state, &mut steady, &mut holds, false), (9, 0));
        assert!(!steady);

        stage::note_published();
        state.prepare_table_srv_cache((12, 4), 2, moved);
        assert_eq!(state.table_srv_slot_cache[&other].slot, 8);
        steady = true;
        assert_eq!(resolve_held(&mut state, &mut steady, &mut holds, false), (10, 0));
        assert!(!steady);

        state.prepare_table_srv_cache((12, 4), 2, moved.wrapping_add(1));
        steady = true;
        assert_eq!(resolve_held(&mut state, &mut steady, &mut holds, true), (11, 0));
        assert!(steady);
        assert!(state.placeholder_slots.is_empty());
        assert_eq!(state.table_srv_slot_cache[&HELD_KEY].slot, 11);
        assert_eq!(holds, [9, 10, 11]);
        assert_eq!(state.singles.remaining, 12..15);
    }

    #[test]
    fn bundle_with_placeholder_hits_bundle_cache() {
        let mut state = State::default();
        state.singles = SingleSlots { heap: 7, remaining: 9..15 };
        state.bundle_slots = SingleSlots { heap: 7, remaining: 40..48 };
        let bundle = crate::pipeline::host::BundlePlan {
            param: 3,
            count: 2,
            entries: vec![(0, 0xFF, 0, 0, 2), (1, 0xFF, 0, 1, 2)],
        };
        let mut holds = Vec::new();
        for _ in 0..2 {
            let mut steady = true;
            let mut slots = smallvec::smallvec![u32::MAX; 2];
            let all = resolve_bundle_entries(&bundle, &mut slots, &mut 0, &mut steady, |_, i, _, steady| {
                Some(if i == 0 { (3, 0) } else { resolve_held(&mut state, steady, &mut holds, false) })
            });
            assert!(!steady);
            let first = state.finish_bundle(slots, 7, ResourceType::Srv, all, |s, sources| {
                assert_eq!(sources, [3, 9]);
                s.bundle_slots.run(7, sources.len() as u32)
            });
            assert_eq!(first, Some(40));
        }
        assert_eq!(state.bundle_slots.remaining, 42..48);
        assert_eq!(state.bundle_cache.len(), 1);
        assert!(!state.bundle_cache.keys().next().unwrap().spilled());
        assert!(!state.bundle_scratch.spilled());
        assert_eq!(holds, [9]);
    }

    #[test]
    fn bundle_keys_keep_eight_views_inline_and_preserve_larger_bundles() {
        for count in [8, 9] {
            let mut state = State::default();
            let slots: BundleSlots = (0..count).collect();
            let start = state.finish_bundle(slots.clone(), 7, ResourceType::Srv, true, |_, sources| {
                assert_eq!(sources, slots.as_slice());
                Some(42)
            });
            assert_eq!(start, Some(42));
            let key = state.bundle_cache.keys().next().unwrap();
            assert_eq!(key.len(), count as usize + 2);
            assert_eq!(key.spilled(), count > 8);
            let hit = state.finish_bundle(slots, 7, ResourceType::Srv, true, |_, _| panic!("already copied"));
            assert_eq!(hit, Some(42));
        }
    }

    #[test]
    fn constant_raw_srv_cache_follows_cbv_key() {
        let mut state = State::default();
        state.singles = SingleSlots { heap: 7, remaining: 9..15 };
        let key = (7, 0x1004, 64);
        let mut bind_cpu = |refresh, indirect, seq| {
            state.prepare_cbv_cache((12, refresh), indirect, seq);
            *state.const_raw_srv.entry(key).or_insert_with(|| state.singles.take(7).unwrap())
        };
        assert_eq!(bind_cpu(4, 8, 2), 9);
        assert_eq!(bind_cpu(4, 8, 2), 9);
        assert_eq!(bind_cpu(5, 8, 2), 10); // defer_copy ended earlier refreshes
        assert_eq!(bind_cpu(5, 9, 2), 11);
        assert_eq!(bind_cpu(5, 9, 3), 12);
    }

    #[test]
    fn transient_zero_is_not_steady_or_cached() {
        let mut state = State::default();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        let key = (7, 3, 16);
        // Exhausted scratch binds the nonzero address of the zero buffer.
        // Retrying under the very same epochs must see the new snapshot.
        let resolve = |s: &mut State, steady: &mut bool, scratch| {
            if let Some((gpu, _)) = s.cached_srv(key) {
                return gpu;
            }
            let (gpu, _) = s.bind_srv_snapshot(key, scratch, |why| {
                why.mark(steady);
                (NULL_SRV, 0)
            });
            assert_eq!(*steady, gpu == REAL_SRV);
            gpu
        };
        for missing in [None, Some(0)] {
            assert_eq!(bind(&mut state, |s, steady| resolve(s, steady, missing)), (NULL_SRV, false, false));
            assert!(!state.srv_gpu_cache.contains_key(&key));
            assert!(!state.srv_pad_gpu_cache.contains_key(&key));
        }
        assert_eq!(bind(&mut state, |s, steady| resolve(s, steady, Some(REAL_SRV))), (REAL_SRV, false, true));
        assert_eq!(state.cached_srv(key), Some((REAL_SRV, 0)));
    }

    #[test]
    fn same_shape_placeholder_is_replaced_on_the_next_bind() {
        // Stand-ins can be a neutral texture with its own hold or a shaped
        // null. Neither may survive publication under the same descriptor key.
        for fallback in [Some(1), None] {
            let mut state = State::default();
            state.set_table_noted(false, 0, 0x2000, Some(0xAA));
            let key = (7, 21, 33, 2);
            let view = View::Shader(1, None);
            let resolve = |state: &mut State, steady: &mut bool, published: bool| {
                state.prepare_table_srv_cache((12, 4), 2, 1);
                assert!(!state.table_srv_slot_cache.contains_key(&key));
                assert!(state.cached_placeholder(key, steady).is_none());
                let made = published.then_some((Some(2), 0, 2));
                let (kind, (resource, bias, shape)) = HeldViewKind::resolve(&view, made, || (fallback, 0, 2));
                assert_eq!(resource, if published { Some(2) } else { fallback });
                assert_eq!(shape, key.3);
                let slot = if published { 10 } else { 9 };
                // Even a successful readability check cannot repair a slot
                // that was already published with a stand-in.
                let binding = PromotedTableSlot { slot, bias, steady: Some(Steady::Texture), texture_writes: 5 };
                assert_eq!(state.bind_promoted_held(key, binding, kind, false, steady), (slot, 0));
                assert_eq!(*steady, published);
                if published { REAL_SRV } else { NULL_SRV }
            };
            assert_eq!(bind(&mut state, |s, steady| resolve(s, steady, false)), (NULL_SRV, false, false));
            assert!(state.table_srv_slot_cache.is_empty());
            crate::descriptor::stage::note_published();
            assert_eq!(bind(&mut state, |s, steady| resolve(s, steady, true)), (REAL_SRV, false, true));
            assert_eq!(state.table_srv_slot_cache[&key].slot, 10);
            assert_eq!(bind(&mut state, |_, _| panic!("real view is replayed")), (REAL_SRV, true, false));
        }
    }

    #[test]
    fn described_null_stays_cacheable() {
        let mut state = State::default();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        let key = (7, 21, 33, 2);
        let described = |state: &mut State, steady: &mut bool| {
            let (kind, ()) = HeldViewKind::resolve(&View::Shader(0, None), None, || ());
            assert_eq!(kind, HeldViewKind::DescribedNull);
            let binding = PromotedTableSlot { slot: 9, bias: 0, steady: Some(Steady::Any), texture_writes: 5 };
            state.bind_promoted_held(key, binding, kind, false, steady);
            NULL_SRV
        };
        assert_eq!(bind(&mut state, described), (NULL_SRV, false, true));
        assert_eq!(state.table_srv_slot_cache[&key].slot, 9);
        assert_eq!(bind(&mut state, |_, _| panic!("described null is replayed")), (NULL_SRV, true, false));
    }

    #[test]
    fn promoted_null_mark_only_clears() {
        for (why, start, end) in [
            (PromotedNull::Described, true, true),
            (PromotedNull::Described, false, false),
            (PromotedNull::Missed, true, false),
            (PromotedNull::Missed, false, false),
        ] {
            let mut steady = start;
            why.mark(&mut steady);
            assert_eq!(steady, end, "{why:?}");
        }
    }

    #[test]
    fn pending_stage_keeps_srv_and_cbv_split() {
        let mut pending = PendingStage::new(make_epoch(), [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES], 0);
        pending.push(PromotedStageArg { value: 1, param: 0, kind: Arg::Srv }, true);
        pending.push(PromotedStageArg { value: 2, param: 1, kind: Arg::Table }, true);
        pending.push(PromotedStageArg { value: 3, param: 2, kind: Arg::Cbv }, true);
        assert_eq!((pending.srv_table_len, pending.total_len, pending.all_steady), (2, 3, true));
        pending.push(PromotedStageArg { value: 4, param: 3, kind: Arg::Cbv }, false);
        assert_eq!((pending.srv_table_len, pending.total_len, pending.all_steady), (2, 4, false));
    }

    #[test]
    fn finish_refuses_changed_texture_writes_or_stage_moves() {
        let mut state = State::default();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        let epoch = make_epoch();
        let snap = snapshot_table_slot(&state.graphics, &state.table_slots[0], 0).unwrap();
        let mut tables = [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES];
        tables[0] = snap;
        let pending = PendingStage::new(epoch, tables, 1);
        let cache = &mut state.promoted_stage_cache;
        assert!(!cache.finish(&pending, 0, 0x5000, 0x9000, false, epoch.texture_writes + 1, epoch.stage_moved));
        assert!(!cache.finish(&pending, 0, 0x5000, 0x9000, false, epoch.texture_writes, epoch.stage_moved + 1));
        assert!(cache.finish(&pending, 0, 0x5000, 0x9000, false, epoch.texture_writes, epoch.stage_moved));
    }

    #[test]
    fn first_raw_buffer_bind_skips_stage_cache_but_keeps_the_list_slot() {
        let mut state = State::default();
        let key = (7, 21, 33, 11);
        let mut steady = true;
        assert_eq!(state.insert_promoted_raw_srv(key, 9, 4, &mut steady), (9, 4));
        assert!(!steady);
        let mut pending = PendingStage::new(make_epoch(), [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES], 0);
        let arg = PromotedStageArg { value: REAL_SRV, param: 3, kind: Arg::Table };
        pending.push(arg, steady);
        let epoch = pending.epoch;
        assert!(!state.promoted_stage_cache.finish(
            &pending, 0, 0x5000, 0x9000, false, epoch.texture_writes, epoch.stage_moved,
        ));

        let slot = state.table_srv_slot_cache.get_mut(&key).unwrap();
        let got = slot.reuse(ResourceType::Srv, false, 77, || panic!("a buffer slot is already readable"));
        assert_eq!(got.ok(), Some((9, 4)));
        assert!(slot.steady.is_some());
    }

    #[test]
    fn direct_create_cbv_invalidates_persistent_promoted_entry() {
        // Persistent table discovery is process-wide and intentionally
        // one-shot. Keep this synthetic registry out of all other tests.
        const CHILD: &str = "TEST_DIRECT_CBV_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .status().unwrap();
            assert!(status.success());
            return;
        }
        #[repr(align(32))]
        struct Slot([u32; 8]);
        let mut slot = Slot([0; 8]);
        let handle = slot.0.as_mut_ptr() as u64;
        let layout = [0u64, 1, 0]; // one slot at byte offset 8
        let object = [layout.as_ptr() as u64, handle];
        let array = [object.as_ptr() as usize];
        let made = 1u8;
        crate::tablefill::persistent_tables(array.as_ptr() as usize, 1, &raw const made as usize, 0, 8);
        let mut state = State::default();
        state.set_table_noted(false, 0, handle, None);
        assert_eq!(state.table_slots[0][0].described, Described::Persistent(0));
        crate::descriptor::create_cbv(std::ptr::null(), &[0x1000, 0, 256, 0], handle);
        state.promoted_stage_cache.sync_epoch(make_epoch());
        let snap = insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 1, 0x1000);
        assert!(hit(&mut state));
        crate::descriptor::create_cbv(std::ptr::null(), &[0x2000, 0, 256, 0], handle);
        assert!(!persistent_tables_unchanged(&[snap]));
        assert!(!hit(&mut state));
    }

    #[test]
    fn promoted_stage_cache_invalidates_on_write_texture_and_all_epochs_read_write_read() {
        let mut state = State::default();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        let base = make_epoch();

        // Simulate v0.7.3 `read -> write -> read` sequence:
        // 1) Read at indirect_epoch=2 populates cache and hits on consecutive read.
        state.promoted_stage_cache.sync_epoch(base);
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x1000, 0x2000);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_some());

        // 2) Intervening GPU write / barrier / dispatch / UAV draw advances `indirect_epoch` -> MUST miss!
        let mut after_write = base;
        after_write.indirect_epoch += 1;
        state.promoted_stage_cache.sync_epoch(after_write);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_none());

        // 3) Re-read after write re-populates with updated GPU VA.
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x3000, 0x4000);
        let hit = state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .expect("hit after re-read");
        assert_eq!(state.promoted_stage_cache.entry(hit.0, hit.1).args[0].value, 0x3000);

        // Verify EVERY single epoch component invalidates immediately.
        let mut current = after_write;
        let bumps: [fn(&mut PromotedStageEpoch); 8] = [
            |e| e.texture_writes += 1,
            |e| e.refresh_epoch += 1,
            |e| e.stage_seq += 1,
            |e| e.stage_moved += 1,
            |e| e.objects_emptied += 1,
            |e| e.live_serial += 1,
            |e| e.heap_key += 0x100,
            |e| e.list_id += 1,
        ];
        for bump in bumps {
            bump(&mut current);
            state.promoted_stage_cache.sync_epoch(current);
            assert!(state
                .promoted_stage_cache
                .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
                .is_none());
            insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x5000, 0x6000);
            assert!(state
                .promoted_stage_cache
                .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
                .is_some());
        }
    }

    #[test]
    fn promoted_stage_cache_invalidates_on_tables_done_clear_reset_and_gen_wrap() {
        let mut state = State::default();
        let populate_slots = |state: &mut State| {
            state.placeholder_slots.insert(HELD_KEY, PlaceholderSlot { slot: 9, bias: 0 });
            state.const_raw_srv.insert((7, 0x1004, 64), 10);
        };
        let check_slots = |state: &State| {
            assert!(state.placeholder_slots.is_empty());
            assert!(state.const_raw_srv.is_empty());
        };
        let epoch = make_epoch();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        state.promoted_stage_cache.sync_epoch(epoch);
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x1000, 0x2000);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_some());

        // `tables_done` invalidates.
        populate_slots(&mut state);
        state.tables_done();
        check_slots(&state);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_none());

        // Re-populate, then `reset` / `clear` invalidates.
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        state.promoted_stage_cache.sync_epoch(epoch);
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x1000, 0x2000);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_some());
        populate_slots(&mut state);
        state.reset(std::ptr::null());
        check_slots(&state);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_none());

        populate_slots(&mut state);
        state.clear();
        check_slots(&state);

        // Generation u32::MAX wraparound must clear stale ways so gen=1 cannot alias old entries.
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        state.promoted_stage_cache.sync_epoch(epoch);
        state.promoted_stage_cache.generation = 1;
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x1000, 0x2000);
        state.promoted_stage_cache.generation = u32::MAX;
        state.promoted_stage_cache.bump_generation();
        assert_eq!(state.promoted_stage_cache.generation, 1);
        check_slots(&state);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_none());
    }
}
