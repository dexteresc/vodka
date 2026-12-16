//! NVIDIA Streamline (`sl.interposer.dll` and its plugins): DLSS frame
//! generation, generated, presented and paced by Streamline itself, with
//! Reflex through Streamline as DLSS-G requires. It is how the layer does
//! DLSS frame generation ([`crate::dlssfg`]); pacing generated frames is
//! what Streamline is for, and the layer has no pacing of its own for them.
//!
//! Set up at the start of every run whose folder has the files, on a card
//! and driver that support DLSS frame generation: Streamline has to be
//! there before the swap chain is made, which is then made through
//! Streamline's factory and is Streamline's proxy (Present, GetBuffer,
//! ResizeBuffers and GetCurrentBackBufferIndex go through it), with frame
//! generation on or off. The integration is Streamline's "manual hooking":
//! the device and queues stay the system's; only the factory, and through
//! it the swap chain, are Streamline's. Where it is not set up (no files,
//! another card, an old driver) the swap chain is the system's, Reflex is
//! the driver's own ([`crate::reflex`]) and DLSS frame generation is not
//! offered.
//!
//! The files are looked for in `LARP_STREAMLINE_DIR`, else in the folder
//! `streamline` beside the program: `sl.interposer.dll` (its signature is
//! checked before it is loaded; it checks its plugins' itself), `sl.common`,
//! `sl.dlss_g`, `sl.reflex`, `sl.pcl` and the model `nvngx_dlssg.dll`.
//! Streamline sets NVIDIA's NGX up in the process with its plugin folders as
//! NGX's model folders, and the layer's own NGX set-up for DLSS upscaling
//! ([`crate::dlss`]) then finds its model only there: with Streamline up and
//! `nvngx_dlss.dll` in `LARP_DLSS_PATH` alone, NGX answers "feature not
//! found" (0xBAD00004). So `LARP_DLSS_PATH` is Streamline's second plugin
//! folder, after its own.
//!
//! Per frame of the title, at its present (`crate::dlssfg`): its camera as
//! Streamline's constants, its depth and motion vectors (the layer's copies
//! of them) and, where the title lays its interface over its picture as
//! planes of their own, its picture without them as the HUD-less colour,
//! tagged on a list of ours that runs before the present; then the present,
//! which Streamline turns into the title's frame and the generated ones,
//! each shown at its time. The frame's number is the one Reflex's markers
//! carry ([`crate::reflex`]), so the constants and the present match.

use std::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::IDXGIFactory2;
use windows::core::Interface;

/// Streamline 2.14.16, the SDK these structures are from.
const SDK_VERSION: u64 = (2 << 48) | (14 << 32) | (16 << 16) | 0xfedc;

const FEATURE_REFLEX: u32 = 3;
const FEATURE_PCL: u32 = 4;
const FEATURE_DLSS_G: u32 = 1000;

/// `PreferenceFlags`.
const DISABLE_CL_STATE_TRACKING: u64 = 1 << 0;
const USE_MANUAL_HOOKING: u64 = 1 << 2;
/// Needed for slSetTagForFrame (tags by frame token); without it every tag is refused.
const USE_FRAME_BASED_RESOURCE_TAGGING: u64 = 1 << 7;
/// `PreferenceFlags::eDisableDebugText`: keep Streamline's on-screen debug text off.
const DISABLE_DEBUG_TEXT: u64 = 1 << 8;

const RESULT_OK: i32 = 0;
/// `sl::Result::eWarnOutOfVRAM` in Streamline v2.14.16 (`sl_result.h`: 39; 24 is `eErrorExceptionHandler`).
const RESULT_WARN_OUT_OF_VRAM: i32 = 39;

/// Both `slDLSSGSetOptions` and `slDLSSGGetState` still succeed and populate
/// state when returning `eWarnOutOfVRAM` (39) on tight-VRAM cards (e.g. 8 GB
/// GPUs past ~7 GB used). Treating 39 as a failure caused the stuck-FG watchdog
/// to kill working DLSS Frame Generation every 90 presents.
#[inline]
const fn dlssg_result_ok(result: i32) -> bool {
    result == RESULT_OK || result == RESULT_WARN_OUT_OF_VRAM
}

const BUFFER_DEPTH: u32 = 0;
const BUFFER_MOTION_VECTORS: u32 = 1;
const BUFFER_HUDLESS: u32 = 2;
/// Streamline 2.14.16 sl_core_types.h, kBufferTypeBidirectionalDistortionField.
const BUFFER_DISTORTION: u32 = 50;

/// `ResourceLifecycle::eOnlyValidNow`: Streamline copies the resource on
/// the list it is tagged with.
const ONLY_VALID_NOW: u32 = 0;

/// `DLSSGFlags::eRetainResourcesWhenOff`.
const RETAIN_RESOURCES_WHEN_OFF: u32 = 1 << 3;

const INVALID_FLOAT: f32 = f32::MAX;

#[repr(C)]
#[derive(Clone, Copy)]
struct Guid(u32, u16, u16, [u8; 8]);

/// `sl::BaseStructure`.
#[repr(C)]
struct Base {
    next: *mut c_void,
    kind: Guid,
    version: usize,
}

impl Base {
    const fn new(kind: Guid, version: usize) -> Self {
        Base { next: std::ptr::null_mut(), kind, version }
    }
}

#[repr(C)]
struct Preferences {
    base: Base,
    show_console: bool,
    log_level: u32,
    paths_to_plugins: *const *const u16,
    num_paths_to_plugins: u32,
    path_to_logs_and_data: *const u16,
    allocate_callback: *const c_void,
    release_callback: *const c_void,
    log_message_callback: Option<unsafe extern "C" fn(u32, *const c_char)>,
    flags: u64,
    features_to_load: *const u32,
    num_features_to_load: u32,
    application_id: u32,
    engine: u32,
    engine_version: *const c_char,
    project_id: *const c_char,
    render_api: u32,
}

/// `sl::AdapterInfo`.
#[repr(C)]
struct AdapterInfo {
    base: Base,
    device_luid: *mut u8,
    device_luid_size_in_bytes: u32,
    vk_physical_device: *mut c_void,
}

#[repr(C)]
struct Viewport {
    base: Base,
    value: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Extent {
    pub top: u32,
    pub left: u32,
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
struct Resource {
    base: Base,
    kind: u8,
    native: *mut c_void,
    memory: *mut c_void,
    view: *mut c_void,
    state: u32,
    width: u32,
    height: u32,
    native_format: u32,
    mip_levels: u32,
    array_layers: u32,
    gpu_virtual_address: u64,
    flags: u32,
    usage: u32,
    internal_flags: u16,
    reserved: u16,
}

#[repr(C)]
struct ResourceTag {
    base: Base,
    resource: *mut Resource,
    kind: u32,
    lifecycle: u32,
    extent: Extent,
}

/// `sl::Constants` (version 2). Matrices are row-major, without jitter.
#[repr(C)]
pub(crate) struct Constants {
    base: Base,
    pub view_to_clip: [[f32; 4]; 4],
    pub clip_to_view: [[f32; 4]; 4],
    pub clip_to_lens_clip: [[f32; 4]; 4],
    pub clip_to_prev_clip: [[f32; 4]; 4],
    pub prev_clip_to_clip: [[f32; 4]; 4],
    /// In render pixels.
    pub jitter: [f32; 2],
    pub mvec_scale: [f32; 2],
    pub pinhole_offset: [f32; 2],
    pub position: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub forward: [f32; 3],
    pub near: f32,
    pub far: f32,
    /// Vertical, radians.
    pub fov: f32,
    pub aspect: f32,
    motion_vectors_invalid_value: f32,
    pub depth_inverted: u8,
    pub camera_motion_included: u8,
    pub motion_vectors_3d: u8,
    pub reset: u8,
    pub orthographic: u8,
    pub motion_vectors_dilated: u8,
    pub motion_vectors_jittered: u8,
    pub min_relative_linear_depth_object_separation: f32,
}

impl Default for Constants {
    fn default() -> Self {
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        Constants {
            base: Base::new(Guid(0xdcd35ad7, 0x4e4a, 0x4bad, [0xa9, 0x0c, 0xe0, 0xc4, 0x9e, 0xb2, 0x3a, 0xfe]), 2),
            view_to_clip: identity,
            clip_to_view: identity,
            clip_to_lens_clip: identity,
            clip_to_prev_clip: identity,
            prev_clip_to_clip: identity,
            jitter: [0.0; 2],
            mvec_scale: [1.0; 2],
            pinhole_offset: [0.0; 2],
            position: [0.0; 3],
            up: [0.0, 1.0, 0.0],
            right: [1.0, 0.0, 0.0],
            forward: [0.0, 0.0, 1.0],
            near: INVALID_FLOAT,
            far: INVALID_FLOAT,
            fov: INVALID_FLOAT,
            aspect: INVALID_FLOAT,
            motion_vectors_invalid_value: INVALID_FLOAT,
            depth_inverted: 0,
            camera_motion_included: 1,
            motion_vectors_3d: 0,
            reset: 0,
            orthographic: 0,
            motion_vectors_dilated: 0,
            motion_vectors_jittered: 0,
            min_relative_linear_depth_object_separation: 40.0,
        }
    }
}

/// `sl::DLSSGOptions` (version 5).
#[repr(C)]
struct DlssgOptions {
    base: Base,
    mode: u32,
    num_frames_to_generate: u32,
    flags: u32,
    dynamic_res_width: u32,
    dynamic_res_height: u32,
    num_back_buffers: u32,
    mvec_depth_width: u32,
    mvec_depth_height: u32,
    color_width: u32,
    color_height: u32,
    color_buffer_format: u32,
    mvec_buffer_format: u32,
    depth_buffer_format: u32,
    hudless_buffer_format: u32,
    ui_buffer_format: u32,
    on_error_callback: *const c_void,
    reserved15: u8,
    queue_parallelism_mode: u32,
    enable_user_interface_recomposition: u8,
    dynamic_target_frame_rate: f32,
}

/// `sl::DLSSGState` (version 4).
#[repr(C)]
struct DlssgState {
    base: Base,
    estimated_vram_usage_in_bytes: u64,
    status: u32,
    min_width_or_height: u32,
    num_frames_actually_presented: u32,
    num_frames_to_generate_max: u32,
    reserved4: u8,
    is_vsync_support_available: u8,
    inputs_processing_completion_fence: *mut c_void,
    last_present_inputs_processing_completion_fence_value: u64,
    is_dynamic_mfg_supported: u8,
}

/// `sl::ReflexOptions`.
#[repr(C)]
struct ReflexOptions {
    base: Base,
    mode: u32,
    frame_limit_us: u32,
    use_markers_to_optimize: bool,
    virtual_key: u16,
    id_thread: u32,
}

const _: () = {
    assert!(size_of::<Base>() == 32);
    assert!(size_of::<Preferences>() == 144);
    assert!(size_of::<Viewport>() == 40);
    assert!(size_of::<AdapterInfo>() == 56);
    assert!(size_of::<Resource>() == 112);
    assert!(size_of::<ResourceTag>() == 64);
    assert!(size_of::<Constants>() == 456);
    assert!(size_of::<DlssgOptions>() == 120);
    assert!(size_of::<DlssgState>() == 88);
    assert!(size_of::<ReflexOptions>() == 48);
};

type Token = *const c_void;

struct Api {
    upgrade_interface: unsafe extern "C" fn(*mut *mut c_void) -> i32,
    new_frame_token: unsafe extern "C" fn(*mut Token, *const u32) -> i32,
    set_constants: unsafe extern "C" fn(*const Constants, Token, *const Viewport) -> i32,
    set_tag_for_frame: unsafe extern "C" fn(Token, *const Viewport, *const ResourceTag, u32, *mut c_void) -> i32,
    dlssg_set_options: unsafe extern "C" fn(*const Viewport, *const DlssgOptions) -> i32,
    dlssg_get_state: unsafe extern "C" fn(*const Viewport, *mut DlssgState, *const DlssgOptions) -> i32,
    reflex_set_options: unsafe extern "C" fn(*const ReflexOptions) -> i32,
    reflex_sleep: unsafe extern "C" fn(Token) -> i32,
    pcl_set_marker: unsafe extern "C" fn(u32, Token) -> i32,
}

// SAFETY: function pointers into a library loaded for the whole run.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

static API: OnceLock<Result<Api, String>> = OnceLock::new();

/// Whether Streamline is set up: the swap chain is its proxy, Reflex goes
/// through it and DLSS frame generation is there.
pub fn active() -> bool {
    matches!(API.get(), Some(Ok(_)))
}

/// Swap-chain buffer count when Streamline owns the swap chain.
/// Defaults to 2 (proven to engage RTX 50 flip metering); `LARP_SL_BUFFERS`
/// overrides within `2..=8` for diagnostics.
pub(crate) fn buffers() -> u32 {
    static BUFFERS: OnceLock<u32> = OnceLock::new();
    *BUFFERS.get_or_init(|| {
        std::env::var("LARP_SL_BUFFERS")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|n| n.clamp(2, 8))
            .unwrap_or(2)
    })
}

fn api() -> Option<&'static Api> {
    API.get()?.as_ref().ok()
}

/// For the settings menu and the log: why Streamline is not set up, if it
/// is not.
pub fn status() -> Option<String> {
    match API.get() {
        Some(Err(why)) => Some(why.clone()),
        _ => None,
    }
}

/// Sets Streamline up for `device`: right after the host device is made,
/// before any swap chain.
pub(crate) fn init(device: &ID3D12Device) {
    load_mfg_unlocker();
    load_dlss_int8();
    let found = API.get_or_init(|| load(device));
    match found {
        Ok(_) => tracing::info!(
            "Streamline: on; DLSS frame generation and Reflex go through it, the swap chain is its proxy"
        ),
        Err(why) => tracing::info!(
            "Streamline: not set up ({why}); no DLSS frame generation, Reflex is the driver's own, the swap chain \
             the system's"
        ),
    }
}

/// Loads the DLL requested by the user for the life of the process. Title
/// startup calls this before creating an NVIDIA device. `init` also calls
/// it before `slInit`.
pub(crate) fn load_mfg_unlocker() {
    static LOAD: std::sync::Once = std::sync::Once::new();
    LOAD.call_once(|| {
        let Some(path) = std::env::var_os("LARP_MFG_UNLOCKER").filter(|p| !p.is_empty()) else { return };
        if dlss_int8_wanted() && dlss_int8_fg() {
            tracing::info!(
                "MFG Unlocker: not loaded; DLSS INT8 provides frame generation (the two crash together; LARP_DLSS_INT8_FG)"
            );
            return;
        }
        let path = match std::path::absolute(&path) {
            Ok(path) => path,
            Err(error) => {
                tracing::warn!(?path, %error, "MFG Unlocker: could not resolve LARP_MFG_UNLOCKER");
                return;
            }
        };
        let name = wide(path.as_os_str());
        // SAFETY: a terminated absolute DLL path explicitly provided by the user.
        let module = unsafe { windows_sys::Win32::System::LibraryLoader::LoadLibraryW(name.as_ptr()) };
        if module.is_null() {
            let error = std::io::Error::last_os_error();
            tracing::warn!(path = %path.display(), %error, "MFG Unlocker: could not load the DLL");
        } else {
            MFG_UNLOCKER_LOADED.store(true, Relaxed);
            tracing::info!(path = %path.display(), "MFG Unlocker: DLL loaded");
        }
    });
}

/// The MFG Unlocker's DLL is loaded ([`load_mfg_unlocker`]).
static MFG_UNLOCKER_LOADED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the MFG Unlocker is loaded: it changes the generated-frame count
/// inside DLSS-G, while Streamline still reports the card's own most (one on
/// RTX 20/30/40), so [`crate::dlssfg`] does not hold to that most. A count
/// Streamline refuses is still stepped down ([`stepped_down_max`]).
/// `LARP_MFG_STREAMLINE_MOST=1` holds to Streamline's most anyway (#198).
pub(crate) fn mfg_unlocker_loaded() -> bool {
    MFG_UNLOCKER_LOADED.load(Relaxed)
        && !matches!(std::env::var("LARP_MFG_STREAMLINE_MOST").as_deref().map(str::trim), Ok("1"))
}

fn dlss_int8_modes(value: &str) -> Result<Option<(&'static str, &'static str)>, ()> {
    let modes = match value.trim().to_ascii_lowercase().as_str() {
        "off" => return Ok(None),
        "auto-precision" | "auto-int8" => ("Auto-INT8", "Mixed"),
        "auto-performance" | "auto-perf" => ("Auto-PERF", "Performance"),
        "m-int8" | "preset-m-precision" => ("M-INT8", "Mixed"),
        "m-perf" | "preset-m-performance" => ("M-PERF", "Performance"),
        "l-int8" | "preset-l-precision" => ("L-INT8", "Mixed"),
        "l-perf" | "preset-l-performance" => ("L-PERF", "Performance"),
        _ => return Err(()),
    };
    Ok(Some(modes))
}

/// The INT8 package's own DLSS frame generation for RTX 20/30
/// (`[General] Enabled=1`), in place of the MFG Unlocker. The two both hook
/// NGX and cannot share a process: sl.common's NGX init fails, Streamline
/// unloads its plugins and a stale sl.common callback left in
/// nvngx_dlss.dll crashes the first DLSS call. So when both are asked for,
/// the package does frame generation and the Unlocker is not loaded.
/// `LARP_DLSS_INT8_FG=1`/`0` overrides that choice.
fn dlss_int8_fg() -> bool {
    match std::env::var("LARP_DLSS_INT8_FG").as_deref().map(str::trim) {
        Ok("1") => true,
        Ok("0") => false,
        _ => std::env::var_os("LARP_MFG_UNLOCKER").is_some_and(|p| !p.is_empty()),
    }
}

/// Whether `LARP_DLSS_INT8` asks for a mode (the proxy will be loaded).
fn dlss_int8_wanted() -> bool {
    std::env::var("LARP_DLSS_INT8").ok().is_some_and(|v| matches!(dlss_int8_modes(&v), Ok(Some(_))))
}

fn dlss_int8_ini(sr_mode: &str, rr_mode: &str, fg: bool) -> String {
    let enabled = u8::from(fg);
    format!(
        "; Generated by VODKA from LARP_DLSS_INT8\n\
         [General]\nEnabled={enabled}\n\n\
         [SuperResolution]\nMode={sr_mode}\n\n\
         [RayReconstruction]\nMode={rr_mode}\n\n\
         [Logging]\nLevel=2\nDirectory=dlssg_sm86\\logs\n"
    )
}

/// The INT8 interposer must be loaded before Streamline or NGX initializes.
pub(crate) fn load_dlss_int8() {
    static LOAD: std::sync::Once = std::sync::Once::new();
    LOAD.call_once(|| {
        let Some(value) = std::env::var_os("LARP_DLSS_INT8") else { return };
        let (sr_mode, rr_mode) = match value.to_str().ok_or(()).and_then(dlss_int8_modes) {
            Ok(Some(modes)) => modes,
            Ok(None) => return,
            Err(()) => {
                tracing::warn!(?value, "DLSS INT8: unrecognized LARP_DLSS_INT8 mode");
                return;
            }
        };
        let dir = match std::env::var_os("LARP_DLSS_INT8_DIR").filter(|dir| !dir.is_empty()) {
            Some(dir) => std::path::absolute(dir),
            None => std::env::current_exe().map(|exe| exe.with_file_name("dlss-int8")),
        };
        let dir = match dir {
            Ok(dir) => dir,
            Err(error) => {
                tracing::warn!(%error, "DLSS INT8: could not resolve the runtime directory");
                return;
            }
        };
        let dll = dir.join("dlssg_sm86.dll");
        let backend = dir.join("dlssg_sm86").join("backend").join("sm86_backend.dll");
        if let Some(missing) = [&dll, &backend].into_iter().find(|path| !path.is_file()) {
            tracing::warn!(
                missing = %missing.display(), directory = %dir.display(),
                "DLSS INT8: install the DLSS INT8 runtime package in this directory or point LARP_DLSS_INT8_DIR to it"
            );
            return;
        }
        let ini = dir.join("dlssg_sm86.ini");
        if let Err(error) = std::fs::write(&ini, dlss_int8_ini(sr_mode, rr_mode, dlss_int8_fg())) {
            tracing::warn!(path = %ini.display(), %error, "DLSS INT8: could not write the runtime configuration");
            return;
        }
        let name = wide(dll.as_os_str());
        // SAFETY: a terminated, absolute path to the explicitly enabled runtime DLL.
        let module = unsafe { windows_sys::Win32::System::LibraryLoader::LoadLibraryW(name.as_ptr()) };
        if module.is_null() {
            let error = std::io::Error::last_os_error();
            tracing::warn!(path = %dll.display(), %error, "DLSS INT8: could not load the DLL");
        } else {
            tracing::info!(path = %dll.display(), sr_mode, rr_mode, frame_generation = dlss_int8_fg(), "DLSS INT8: DLL loaded");
        }
    });
}

/// The folder of Streamline's files.
fn folder() -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os("LARP_STREAMLINE_DIR").filter(|d| !d.is_empty()) {
        return Some(dir.into());
    }
    Some(std::env::current_exe().ok()?.parent()?.join("streamline"))
}

fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    s.encode_wide().chain(Some(0)).collect()
}

/// Streamline 2.14.16 calls `setDynamicMFGParams` (RTX 50 dynamic MFG) on every
/// present even on Ada/Wine cards where it is unsupported, flooding logs at 60 Hz.
fn is_dynamic_mfg_noise(text: &str) -> bool {
    text.contains("setDynamicMFGParams") && text.contains("failed with status 1")
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: Streamline's terminated message, for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    if is_dynamic_mfg_noise(text) {
        static SAID_DYNAMIC_MFG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID_DYNAMIC_MFG.swap(true, Relaxed) {
            tracing::debug!("Streamline: {text} (harmless on non-MFG GPUs; further occurrences suppressed)");
        }
        return;
    }
    match kind {
        2 => tracing::error!("Streamline: {text}"),
        1 => tracing::warn!("Streamline: {text}"),
        _ => tracing::debug!("Streamline: {text}"),
    }
}

// Adapted from timorjay, VODKA #979.
/// Streamline 2.14.16 resolves each local plugin relative to its OTA cache
/// during slInit. An access denial in weakly_canonical can leave the plugin
/// uninitialized and crash the interposer. A missing cache is normal: check
/// its nearest existing ancestor, and leave unrelated errors to Streamline.
fn check_ngx_path(
    path: &std::path::Path,
    mut resolve: impl FnMut(&std::path::Path) -> std::io::Result<std::path::PathBuf>,
) -> Result<(), String> {
    use std::io::ErrorKind;
    for parent in path.ancestors() {
        match resolve(parent) {
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) if e.kind() == ErrorKind::PermissionDenied => {
                return Err(format!("cannot access the NVIDIA NGX model cache ({e})"));
            }
            _ => break,
        }
    }
    Ok(())
}

// Keep the exact SDK call and numeric result in the startup log. F10
// abbreviates only this prefix so the applicable remedy fits on one row.
pub(crate) const SUPPORT_RESULT: &str = "slIsFeatureSupported result ";

pub(crate) fn support_error(result: i32) -> String {
    // Streamline v2.14.16, sl_result.h. This check runs before the driver
    // reports a maximum multiplier. A failure here says nothing about 4x.
    let advice = match result {
        2 => "Update the NVIDIA driver and relaunch the game",
        3 => "Update Windows and restart the PC",
        4 => "Enable hardware-accelerated GPU scheduling and reboot",
        6 => "No supported GPU found. Check the selected GPU and driver",
        7 => "Selected GPU unsupported. Verify the GPU in launcher.log",
        _ => "Check the Streamline details in launcher.log",
    };
    format!("{SUPPORT_RESULT}{result} - {advice}")
}

fn load(device: &ID3D12Device) -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    let dir = folder().ok_or("no folder for its files")?;
    let interposer = dir.join("sl.interposer.dll");
    if !interposer.is_file() {
        return Err(format!("no {}", interposer.display()));
    }
    verify_signature(&interposer)?;
    if !crate::host::on_wine() {
        use std::path::{Path, PathBuf};
        let cache = crate::dlss::registry_text(
            r"SOFTWARE\NVIDIA Corporation\Global\NGXCore",
            "OTACachePath",
        )
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("ProgramData").map(|p| PathBuf::from(p).join("NVIDIA/NGX/models"))
        });
        if let Some(cache) = cache {
            check_ngx_path(&cache, Path::canonicalize)?;
        }
    }
    let path = wide(interposer.as_os_str());
    // SAFETY: a terminated full path to a signed library.
    let module = unsafe { LoadLibraryW(path.as_ptr()) };
    if module.is_null() {
        return Err(format!("{} would not load", interposer.display()));
    }
    let export = |name: &CStr| {
        // SAFETY: a loaded module and a terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *mut c_void)
            .ok_or_else(|| format!("sl.interposer.dll has no {}", name.to_string_lossy()))
    };
    type Init = unsafe extern "C" fn(*const Preferences, u64) -> i32;
    type SetDevice = unsafe extern "C" fn(*mut c_void) -> i32;
    type FeatureFunction = unsafe extern "C" fn(u32, *const c_char, *mut *mut c_void) -> i32;
    type FeatureSupported = unsafe extern "C" fn(u32, *const AdapterInfo) -> i32;
    type Shutdown = unsafe extern "C" fn() -> i32;
    // SAFETY: each export is Streamline's function of that name, with its
    // signature from the SDK's `sl_core_api.h`.
    let (sl_init, shutdown, supported, set_device, feature_function, upgrade_interface, new_frame_token, set_constants, set_tag_for_frame) = unsafe {
        (
            std::mem::transmute::<*mut c_void, Init>(export(c"slInit")?),
            std::mem::transmute::<*mut c_void, Shutdown>(export(c"slShutdown")?),
            std::mem::transmute::<*mut c_void, FeatureSupported>(export(c"slIsFeatureSupported")?),
            std::mem::transmute::<*mut c_void, SetDevice>(export(c"slSetD3DDevice")?),
            std::mem::transmute::<*mut c_void, FeatureFunction>(export(c"slGetFeatureFunction")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut *mut c_void) -> i32>(export(c"slUpgradeInterface")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut Token, *const u32) -> i32>(export(c"slGetNewFrameToken")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const Constants, Token, *const Viewport) -> i32>(export(
                c"slSetConstants",
            )?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Token, *const Viewport, *const ResourceTag, u32, *mut c_void) -> i32>(
                export(c"slSetTagForFrame")?,
            ),
        )
    };
    // Kept for the run: Streamline may read the preferences' strings later.
    // Its own folder first, then DLSS's (the module's comment).
    let dlss = std::env::var_os("LARP_DLSS_PATH").filter(|p| !p.is_empty());
    let paths: &'static [*const u16] = Box::leak(
        std::iter::once(dir.as_os_str())
            .chain(dlss.as_deref())
            .map(|p| Box::leak(wide(p).into_boxed_slice()).as_ptr())
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let features: &'static [u32; 3] = &[FEATURE_DLSS_G, FEATURE_REFLEX, FEATURE_PCL];
    let preferences = Preferences {
        base: Base::new(Guid(0x1ca10965, 0xbf8e, 0x432b, [0x8d, 0xa1, 0x67, 0x16, 0xd8, 0x79, 0xfb, 0x14]), 1),
        show_console: false,
        log_level: 1,
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: paths.len() as u32,
        path_to_logs_and_data: std::ptr::null(),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No over-the-air updates: only the signed files in the folder.
        flags: USE_MANUAL_HOOKING | DISABLE_CL_STATE_TRACKING | USE_FRAME_BASED_RESOURCE_TAGGING | DISABLE_DEBUG_TEXT,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: 0,
        engine_version: c"1.0".as_ptr(),
        project_id: c"6f1a7c9e-2b54-4d3f-9a1e-7c2d5b8e4f31".as_ptr(),
        render_api: 1,
    };
    // SAFETY: preferences of the SDK's layout, alive for the call (its
    // pointers for the run).
    let result = unsafe { sl_init(&preferences, SDK_VERSION) };
    if result != 0 {
        return Err(format!("slInit: result {result} (sl_result.h)"));
    }
    // From here Streamline is initialised: all of it is there, or it is
    // shut down again and the run goes on without it.
    let set_up = || -> Result<Api, String> {
        // Frame generation on this card, system and driver, before anything
        // is made for it: the card the host device is on.
        // SAFETY: the host device.
        let mut luid = unsafe { device.GetAdapterLuid() };
        let adapter = AdapterInfo {
            base: Base::new(Guid(0x0677315f, 0xa746, 0x4492, [0x9f, 0x42, 0xcb, 0x61, 0x42, 0xc9, 0xc3, 0xd4]), 1),
            device_luid: std::ptr::from_mut(&mut luid).cast(),
            device_luid_size_in_bytes: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        // SAFETY: an adapter description of the SDK's layout, alive for the call.
        let result = unsafe { supported(FEATURE_DLSS_G, &adapter) };
        if result != 0 {
            return Err(support_error(result));
        }
        // SAFETY: the host device, which lives as long as the process.
        let result = unsafe { set_device(device.as_raw()) };
        if result != 0 {
            return Err(format!("slSetD3DDevice: result {result}"));
        }
        let function = |feature: u32, name: &CStr| {
            let mut f = std::ptr::null_mut();
            // SAFETY: a feature number, a terminated name and the out pointer.
            let result = unsafe { feature_function(feature, name.as_ptr(), &mut f) };
            if result != 0 || f.is_null() {
                Err(format!("{}: result {result} (is its plugin in the folder?)", name.to_string_lossy()))
            } else {
                Ok(f)
            }
        };
        // SAFETY: each is the feature's function of that name, with its
        // signature from the SDK's `sl_dlss_g.h`, `sl_reflex.h` and `sl_pcl.h`.
        let api = unsafe {
            Api {
                upgrade_interface,
                new_frame_token,
                set_constants,
                set_tag_for_frame,
                dlssg_set_options: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const Viewport, *const DlssgOptions) -> i32>(
                    function(FEATURE_DLSS_G, c"slDLSSGSetOptions")?,
                ),
                dlssg_get_state: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*const Viewport, *mut DlssgState, *const DlssgOptions) -> i32,
                >(function(FEATURE_DLSS_G, c"slDLSSGGetState")?),
                reflex_set_options: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const ReflexOptions) -> i32>(function(
                    FEATURE_REFLEX,
                    c"slReflexSetOptions",
                )?),
                reflex_sleep: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Token) -> i32>(function(
                    FEATURE_REFLEX,
                    c"slReflexSleep",
                )?),
                pcl_set_marker: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u32, Token) -> i32>(function(
                    FEATURE_PCL,
                    c"slPCLSetMarker",
                )?),
            }
        };
        Ok(api)
    };
    let api = set_up();
    if api.is_err() {
        // SAFETY: Streamline's own shutdown, after its init; nothing of ours holds anything of it.
        unsafe { shutdown() };
    }
    api
}

/// Checks the Authenticode signature of `path` (`WinVerifyTrust`, no
/// prompt, no revocation lookup).
fn verify_signature(path: &std::path::Path) -> Result<(), String> {
    verify(path, None)
}

/// [`verify_signature`], and that the certificate `path` is signed with is
/// issued to `signer` (its subject's simple display name, the name Windows
/// shows under Digital Signatures): a valid signature of anyone else's is
/// refused.
pub(crate) fn verify_signed_by(path: &std::path::Path, signer: &str) -> Result<(), String> {
    verify(path, Some(signer))
}

fn verify(path: &std::path::Path, signer: Option<&str>) -> Result<(), String> {
    #[repr(C)]
    struct FileInfo {
        size: u32,
        path: *const u16,
        file: *mut c_void,
        subject: *const Guid,
    }
    #[repr(C)]
    struct TrustData {
        size: u32,
        policy_callback_data: *mut c_void,
        sip_client_data: *mut c_void,
        ui_choice: u32,
        revocation_checks: u32,
        union_choice: u32,
        file: *mut FileInfo,
        state_action: u32,
        state_data: *mut c_void,
        url_reference: *const u16,
        provider_flags: u32,
        ui_context: u32,
        signature_settings: *mut c_void,
    }
    /// The start of `CRYPT_PROVIDER_CERT` (`wintrust.h`): what is read of it.
    #[repr(C)]
    struct ProviderCert {
        size: u32,
        cert: *const c_void,
    }
    #[link(name = "wintrust")]
    unsafe extern "system" {
        fn WinVerifyTrust(window: *mut c_void, action: *const Guid, data: *mut TrustData) -> i32;
        fn WTHelperProvDataFromStateData(state: *mut c_void) -> *mut c_void;
        fn WTHelperGetProvSignerFromChain(
            provider: *mut c_void,
            signer: u32,
            counter_signer: i32,
            counter: u32,
        ) -> *mut c_void;
        fn WTHelperGetProvCertFromChain(signer: *mut c_void, cert: u32) -> *mut ProviderCert;
    }
    #[link(name = "crypt32")]
    unsafe extern "system" {
        fn CertGetNameStringW(
            cert: *const c_void,
            kind: u32,
            flags: u32,
            kind_parameter: *const c_void,
            name: *mut u16,
            length: u32,
        ) -> u32;
    }
    /// `CERT_NAME_SIMPLE_DISPLAY_TYPE`.
    const SIMPLE_DISPLAY: u32 = 4;
    const GENERIC_VERIFY_V2: Guid = Guid(0x00aac56b, 0xcd44, 0x11d0, [0x8c, 0xc2, 0x00, 0xc0, 0x4f, 0xc2, 0x95, 0xee]);
    let name = wide(path.as_os_str());
    let mut file = FileInfo { size: size_of::<FileInfo>() as u32, path: name.as_ptr(), file: std::ptr::null_mut(), subject: std::ptr::null() };
    let mut data = TrustData {
        size: size_of::<TrustData>() as u32,
        policy_callback_data: std::ptr::null_mut(),
        sip_client_data: std::ptr::null_mut(),
        ui_choice: 2,        // WTD_UI_NONE
        revocation_checks: 0, // WTD_REVOKE_NONE
        union_choice: 1,     // WTD_CHOICE_FILE
        file: &mut file,
        state_action: 1, // WTD_STATEACTION_VERIFY
        state_data: std::ptr::null_mut(),
        url_reference: std::ptr::null(),
        // NR verification must stay offline, including chain retrieval.
        // Preserve Streamline's existing policy for its own components.
        provider_flags: if signer.is_some() { 0x1010 } else { 0x10 }, // WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE
        ui_context: 0,
        signature_settings: std::ptr::null_mut(),
    };
    // SAFETY: structures of the layouts `wintrust.h` gives, alive for the
    // calls; the signer's certificate is read from the verification's
    // state while it is open (the first certificate of the first signer's
    // chain is the one it signed with), and the state is closed again.
    let (status, signed_by) = unsafe {
        let status = WinVerifyTrust(std::ptr::null_mut(), &GENERIC_VERIFY_V2, &mut data);
        let signed_by = if status == 0 && signer.is_some() {
            let provider = WTHelperProvDataFromStateData(data.state_data);
            let first = if provider.is_null() {
                std::ptr::null_mut()
            } else {
                WTHelperGetProvSignerFromChain(provider, 0, 0, 0)
            };
            let cert = if first.is_null() {
                std::ptr::null_mut()
            } else {
                WTHelperGetProvCertFromChain(first, 0)
            };
            if cert.is_null() || (*cert).cert.is_null() {
                None
            } else {
                let mut name = [0u16; 256];
                let length = CertGetNameStringW(
                    (*cert).cert,
                    SIMPLE_DISPLAY,
                    0,
                    std::ptr::null(),
                    name.as_mut_ptr(),
                    name.len() as u32,
                );
                // The count includes the terminating null; 1 is no name.
                (length > 1).then(|| String::from_utf16_lossy(&name[..length as usize - 1]))
            }
        } else {
            None
        };
        data.state_action = 2; // WTD_STATEACTION_CLOSE
        WinVerifyTrust(std::ptr::null_mut(), &GENERIC_VERIFY_V2, &mut data);
        (status, signed_by)
    };
    if status != 0 {
        return Err(format!("{} is not validly signed (WinVerifyTrust {:#010x})", path.display(), status as u32));
    }
    match (signer, signed_by) {
        (None, _) => Ok(()),
        (Some(wanted), Some(name)) if name == wanted => Ok(()),
        (Some(wanted), Some(name)) => {
            Err(format!("{} is signed by {name}, not {wanted}", path.display()))
        }
        (Some(wanted), None) => Err(format!(
            "{}: who signed it could not be read (wanted {wanted})",
            path.display()
        )),
    }
}

/// `factory` as Streamline's proxy, through which the swap chain is made;
/// `None` without Streamline or if it refused.
pub(crate) fn upgrade_factory(factory: &IDXGIFactory2) -> Option<IDXGIFactory2> {
    let api = api()?;
    // The proxy takes over this reference.
    let mut raw = factory.clone().into_raw();
    // SAFETY: a DXGI factory's pointer with a reference of its own.
    let result = unsafe { (api.upgrade_interface)(&mut raw) };
    // SAFETY: on success the proxy, else the factory, each with that reference.
    let upgraded = unsafe { IDXGIFactory2::from_raw(raw) };
    if result != 0 {
        tracing::error!(result, "Streamline: slUpgradeInterface refused the factory; the swap chain is the system's and DLSS frame generation shows no frames of its own");
        return None;
    }
    Some(upgraded)
}

fn token(api: &Api, frame: u64) -> Option<Token> {
    let index = (frame as u32).max(1);
    let mut token: Token = std::ptr::null();
    // SAFETY: the out pointer and the frame's number.
    let result = unsafe { (api.new_frame_token)(&mut token, &index) };
    (result == 0 && !token.is_null()).then_some(token)
}

fn viewport() -> Viewport {
    Viewport { base: Base::new(Guid(0x171b6435, 0x9b3c, 0x4fc8, [0x99, 0x94, 0xfb, 0xe5, 0x25, 0x69, 0xaa, 0xa4]), 1), value: 0 }
}

/// Results other than success, said once each per call.
fn said(call: &'static str, result: i32) {
    use std::sync::Mutex;
    static SAID: Mutex<Vec<(&str, i32)>> = Mutex::new(Vec::new());
    if result == 0 {
        return;
    }
    let mut seen = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(call, result)) {
        seen.push((call, result));
        tracing::warn!(result, "Streamline: {call} did not succeed (sl_result.h; said once per result)");
    }
}

/// Reflex's mode through Streamline: 0 off, 1 low latency, 2 with boost.
/// False if Streamline refused it.
pub(crate) fn reflex_mode(mode: u32) -> bool {
    let Some(api) = api() else { return false };
    let options = ReflexOptions {
        base: Base::new(Guid(0xf03af81a, 0x6d0b, 0x4902, [0xa6, 0x51, 0xc4, 0x96, 0x5e, 0x21, 0x54, 0x34]), 1),
        mode,
        frame_limit_us: 0,
        use_markers_to_optimize: true,
        virtual_key: 0,
        id_thread: 0,
    };
    // SAFETY: options of the SDK's layout, alive for the call.
    let result = unsafe { (api.reflex_set_options)(&options) };
    said("slReflexSetOptions", result);
    result == 0
}

/// Reflex's sleep before the simulation of frame `frame`.
pub(crate) fn reflex_sleep(frame: u64) -> bool {
    let Some(api) = api() else { return false };
    let Some(token) = token(api, frame) else { return false };
    // SAFETY: a token Streamline gave.
    let result = unsafe { (api.reflex_sleep)(token) };
    said("slReflexSleep", result);
    result == 0
}

/// A latency marker (`PCLMarker`: 0 simulation start .. 5 present end) for
/// frame `frame`.
pub(crate) fn marker(kind: u32, frame: u64) -> bool {
    let Some(api) = api() else { return false };
    let Some(token) = token(api, frame) else { return false };
    // SAFETY: a marker of the enum and a token Streamline gave.
    let result = unsafe { (api.pcl_set_marker)(kind, token) };
    said("slPCLSetMarker", result);
    result == 0
}

/// The camera of frame `frame`.
pub(crate) fn set_constants(frame: u64, constants: &Constants) -> bool {
    let Some(api) = api() else { return false };
    let Some(token) = token(api, frame) else { return false };
    let viewport = viewport();
    // SAFETY: constants of the SDK's layout and a token Streamline gave.
    let result = unsafe { (api.set_constants)(constants, token, &viewport) };
    said("slSetConstants", result);
    result == 0
}

/// One of frame `frame`'s inputs: a texture of ours in legacy state
/// `state`, and the part of it the frame uses.
pub(crate) struct Tag<'a> {
    pub texture: &'a ID3D12Resource,
    pub state: u32,
    pub extent: Extent,
}

/// Tags frame `frame`'s depth, motion vectors and (if there is one) its
/// HUD-less picture on `list`, which runs before its present: Streamline
/// copies each there.
pub(crate) fn tag(frame: u64, list: &ID3D12GraphicsCommandList, depth: Tag, vectors: Tag, hudless: Option<Tag>, distortion: Option<Tag>) -> bool {
    let Some(api) = api() else { return false };
    let Some(token) = token(api, frame) else { return false };
    let resource = |t: &Tag| {
        // SAFETY: a live texture of ours.
        let desc = unsafe { t.texture.GetDesc() };
        Resource {
            base: Base::new(Guid(0x3a9d70cf, 0x2418, 0x4b72, [0x83, 0x91, 0x13, 0xf8, 0x72, 0x1c, 0x72, 0x61]), 1),
            kind: 0,
            native: t.texture.as_raw(),
            memory: std::ptr::null_mut(),
            view: std::ptr::null_mut(),
            state: t.state,
            width: desc.Width as u32,
            height: desc.Height,
            native_format: desc.Format.0 as u32,
            mip_levels: u32::from(desc.MipLevels),
            array_layers: u32::from(desc.DepthOrArraySize),
            gpu_virtual_address: 0,
            flags: desc.Flags.0 as u32,
            usage: 0,
            internal_flags: 0,
            reserved: 0,
        }
    };
    let mut inputs = [
        Some((resource(&depth), BUFFER_DEPTH, depth.extent)),
        Some((resource(&vectors), BUFFER_MOTION_VECTORS, vectors.extent)),
        hudless.as_ref().map(|h| (resource(h), BUFFER_HUDLESS, h.extent)),
        distortion.as_ref().map(|d| (resource(d), BUFFER_DISTORTION, d.extent)),
    ];
    let mut tags = std::array::from_fn::<ResourceTag, 4, _>(|_| ResourceTag {
        base: Base::new(Guid(0x4c6a5aad, 0xb445, 0x496c, [0x87, 0xff, 0x1a, 0xf3, 0x84, 0x5b, 0xe6, 0x53]), 1),
        resource: std::ptr::null_mut(),
        kind: 0,
        lifecycle: ONLY_VALID_NOW,
        extent: Extent::default(),
    });
    let mut count = 0usize;
    for (r, kind, extent) in inputs.iter_mut().flatten() {
        tags[count] = ResourceTag {
            base: Base::new(Guid(0x4c6a5aad, 0xb445, 0x496c, [0x87, 0xff, 0x1a, 0xf3, 0x84, 0x5b, 0xe6, 0x53]), 1),
            resource: r,
            kind: *kind,
            lifecycle: ONLY_VALID_NOW,
            extent: *extent,
        };
        count += 1;
    }
    let viewport = viewport();
    // SAFETY: tags of the SDK's layout over stack resources alive for the call;
    // an open list of ours.
    let result = unsafe { (api.set_tag_for_frame)(token, &viewport, tags.as_ptr(), count as u32, list.as_raw()) };
    said("slSetTagForFrame", result);
    result == 0
}

/// The DLSS-G options last given: 0 for none yet, else 1 + mode * 8 +
/// frames generated.
static GIVEN: AtomicU32 = AtomicU32::new(0);
/// If Streamline rejected a higher requested `num_frames_to_generate` (e.g.
/// 3x/4x on a card whose driver caps DLSS-G at 2x), remember the stepped-down
/// maximum so we don't churn `slDLSSGSetOptions` on every present.
static STEPPED_DOWN_MAX: AtomicU32 = AtomicU32::new(0);

/// Hard ceiling recorded if `slDLSSGSetOptions` explicitly refused a higher
/// requested frame count on this card/driver.
pub(crate) fn stepped_down_max() -> Option<u32> {
    let cap = STEPPED_DOWN_MAX.load(Relaxed);
    (cap > 0).then_some(cap)
}

/// DLSS-G on (`count` frames generated to each of the title's) or off,
/// for the presents after this; given only where it changes. Its resources
/// are kept while it is off, so it comes back without a stall.
/// Returns `Some(active_count)` on success (possibly stepped down to what the
/// card supports), or `None` if Streamline refused even 1 generated frame.
pub(crate) fn dlssg(on: bool, count: u32) -> Option<u32> {
    let api = api()?;
    let requested = count.max(1);
    let effective = if on {
        let cap = STEPPED_DOWN_MAX.load(Relaxed);
        if cap > 0 { requested.min(cap) } else { requested }
    } else {
        requested
    };
    let key = 1 + u32::from(on) * 8 + effective;
    if GIVEN.load(Relaxed) == key {
        return Some(effective);
    }
    let viewport = viewport();
    let mut try_count = effective;
    loop {
        let options = DlssgOptions {
            base: Base::new(Guid(0xfac5f1cb, 0x2dfd, 0x4f36, [0xa1, 0xe6, 0x3a, 0x9e, 0x86, 0x52, 0x56, 0xc5]), 5),
            mode: u32::from(on),
            num_frames_to_generate: try_count,
            flags: RETAIN_RESOURCES_WHEN_OFF,
            dynamic_res_width: 0,
            dynamic_res_height: 0,
            num_back_buffers: 0,
            mvec_depth_width: 0,
            mvec_depth_height: 0,
            color_width: 0,
            color_height: 0,
            color_buffer_format: 0,
            mvec_buffer_format: 0,
            depth_buffer_format: 0,
            hudless_buffer_format: 0,
            ui_buffer_format: 0,
            on_error_callback: std::ptr::null(),
            reserved15: 2,
            queue_parallelism_mode: 0,
            enable_user_interface_recomposition: 0,
            dynamic_target_frame_rate: 0.0,
        };
        // SAFETY: options of the SDK's layout, alive for the call.
        let result = unsafe { (api.dlssg_set_options)(&viewport, &options) };
        if dlssg_result_ok(result) {
            if on && try_count < requested {
                STEPPED_DOWN_MAX.store(try_count, Relaxed);
                tracing::info!(
                    requested,
                    active = try_count,
                    "Streamline: stepped DLSS-G generated frame count down to what this card supports"
                );
            }
            GIVEN.store(1 + u32::from(on) * 8 + try_count, Relaxed);
            tracing::debug!(on, count = try_count, result, "Streamline: DLSS-G options given");
            return Some(try_count);
        }
        if on && try_count > 1 {
            try_count -= 1;
            continue;
        }
        said("slDLSSGSetOptions", result);
        return None;
    }
}

/// Schedules a clean two-frame off -> on `slDLSSGSetOptions` cycle regardless
/// of `GIVEN`, recovering DLSS-G after window focus loss (Alt-Tab) or stuck
/// retries without calling `slDLSSGSetOptions` twice on the same frame (#227).
///
/// This frame calls `slDLSSGSetOptions(Off)` once and leaves `GIVEN` in the off
/// state; the next present's `dlssg(true, count)` call sees `GIVEN != on` and
/// re-enables DLSS-G cleanly on frame N+1. Returns the count for that next
/// request, or `None` if Streamline is unavailable or refused the off call.
pub(crate) fn dlssg_rearm(count: u32) -> Option<u32> {
    // A failed off call must also invalidate the cached on state so the
    // next present retries instead of reporting a cache hit.
    GIVEN.store(0, Relaxed);
    dlssg(false, 1)?;
    let requested = count.clamp(1, 3);
    let cap = STEPPED_DOWN_MAX.load(Relaxed);
    Some(if cap > 0 { requested.min(cap) } else { requested })
}

/// Turns DLSS-G off cleanly before `IDXGISwapChain::ResizeBuffers` so
/// Streamline releases its swap-chain references before resize, and resets
/// `GIVEN` so the next present re-applies options.
pub(crate) fn resizing() {
    if !active() {
        return;
    }
    let _ = dlssg(false, 1);
    GIVEN.store(0, Relaxed);
}

/// Whether Streamline reported DLSS-G VSync support (`is_vsync_support_available`):
/// 0 unknown (not queried yet), 1 unsupported, 2 supported.
static VSYNC_SUPPORTED: AtomicU32 = AtomicU32::new(0);

/// Whether Streamline's `slDLSSGGetState` reported `is_vsync_support_available`.
pub(crate) fn dlssg_vsync_supported() -> Option<bool> {
    match VSYNC_SUPPORTED.load(Relaxed) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// DLSS-G's state: its status bits (`DLSSGStatus`, 0 fine), the frames it
/// presented to each of the title's since the last ask, and the most it
/// can generate to one.
pub(crate) fn dlssg_state() -> Option<(u32, u32, u32)> {
    let api = api()?;
    let mut state = DlssgState {
        base: Base::new(Guid(0xcc8ac8e1, 0xa179, 0x44f5, [0x97, 0xfa, 0xe7, 0x41, 0x12, 0xf9, 0xbc, 0x61]), 4),
        estimated_vram_usage_in_bytes: 0,
        status: 0,
        min_width_or_height: 0,
        num_frames_actually_presented: 0,
        num_frames_to_generate_max: 0,
        reserved4: 0,
        is_vsync_support_available: 0,
        inputs_processing_completion_fence: std::ptr::null_mut(),
        last_present_inputs_processing_completion_fence_value: 0,
        is_dynamic_mfg_supported: 0,
    };
    let viewport = viewport();
    // SAFETY: a state of the SDK's layout for it to write; no options.
    let result = unsafe { (api.dlssg_get_state)(&viewport, &mut state, std::ptr::null()) };
    if dlssg_result_ok(result) {
        if result == RESULT_WARN_OUT_OF_VRAM {
            static WARNED_VRAM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED_VRAM.swap(true, Relaxed) {
                tracing::info!(
                    estimated_vram_mb = state.estimated_vram_usage_in_bytes >> 20,
                    status = format_args!("{:#x}", state.status),
                    presented = state.num_frames_actually_presented,
                    "Streamline: slDLSSGGetState returned eWarnOutOfVRAM (39); keeping DLSS-G active with reported state"
                );
            }
        }
        let vsync_ok = state.is_vsync_support_available != 0;
        let encoded = if vsync_ok { 2 } else { 1 };
        if VSYNC_SUPPORTED.swap(encoded, Relaxed) != encoded {
            tracing::info!(
                dlssg_vsync_supported = vsync_ok,
                vsync_requested = crate::host::vsync_requested(),
                "Streamline: DLSS-G VSync support reported"
            );
        }
        Some((state.status, state.num_frames_actually_presented, state.num_frames_to_generate_max))
    } else {
        said("slDLSSGGetState", result);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::{dlss_int8_ini, dlss_int8_modes};

    #[test]
    fn support_error_keeps_the_probe_result_and_only_its_remedy() {
        for (code, hint) in [
            (2, "NVIDIA driver"),
            (3, "Update Windows"),
            (4, "hardware-accelerated GPU scheduling"),
            (6, "No supported GPU"),
            (7, "Selected GPU unsupported"),
            (123, "launcher.log"),
        ] {
            let reason = super::support_error(code);
            assert!(reason.starts_with(&format!("slIsFeatureSupported result {code} - ")));
            assert!(reason.contains(hint));
            assert_eq!(reason.contains("GPU scheduling"), code == 4);
        }
    }

    #[test]
    fn streamline_falls_back_only_on_cache_access_denial() {
        use std::io::ErrorKind::{Interrupted, NotFound, PermissionDenied};
        use std::path::Path;
        let path = Path::new(r"C:\ProgramData\NVIDIA\NGX\models");
        let blocked = super::check_ngx_path(path, |_| Err(PermissionDenied.into()));
        assert!(blocked.unwrap_err().contains("NGX"));
        assert!(super::check_ngx_path(path, |_| Err(Interrupted.into())).is_ok());
        // A new driver installation may have no models folder yet.
        assert!(super::check_ngx_path(path, |_| Err(NotFound.into())).is_ok());
        assert!(super::check_ngx_path(path, |p| Ok(p.to_owned())).is_ok());
    }

    #[test]
    fn missing_leaf_still_checks_the_nearest_existing_parent() {
        use std::io::ErrorKind::{NotFound, PermissionDenied};
        use std::path::Path;
        let path = Path::new(r"C:\ProgramData\NVIDIA\NGX\models");
        let result = super::check_ngx_path(path, |p| {
            Err(if p == path {
                NotFound
            } else {
                PermissionDenied
            }
            .into())
        });
        assert!(result.is_err());
        // No higher-level probe if the requested folder itself resolved.
        assert!(
            super::check_ngx_path(path, |p| {
                assert_eq!(p, path);
                Ok(p.to_owned())
            })
            .is_ok()
        );
    }

    #[test]
    fn dlss_int8_accepts_modes_and_aliases_case_insensitively() {
        for (names, modes) in [
            (["auto-precision", "auto-int8"], ("Auto-INT8", "Mixed")),
            (["auto-performance", "auto-perf"], ("Auto-PERF", "Performance")),
            (["m-int8", "preset-m-precision"], ("M-INT8", "Mixed")),
            (["m-perf", "preset-m-performance"], ("M-PERF", "Performance")),
            (["l-int8", "preset-l-precision"], ("L-INT8", "Mixed")),
            (["l-perf", "preset-l-performance"], ("L-PERF", "Performance")),
        ] {
            for name in names {
                assert_eq!(dlss_int8_modes(&name.to_ascii_uppercase()), Ok(Some(modes)));
            }
        }
        assert_eq!(dlss_int8_modes(" Off "), Ok(None));
        assert_eq!(dlss_int8_modes("enable"), Err(()));
        assert_eq!(dlss_int8_modes(""), Err(()));
    }

    #[test]
    fn dlss_int8_ini_configures_sr_and_rr_with_frame_generation_disabled() {
        let (sr_mode, rr_mode) = dlss_int8_modes("preset-l-performance").unwrap().unwrap();
        assert_eq!(
            dlss_int8_ini(sr_mode, rr_mode, false),
            concat!(
                "; Generated by VODKA from LARP_DLSS_INT8\n",
                "[General]\nEnabled=0\n\n",
                "[SuperResolution]\nMode=L-PERF\n\n",
                "[RayReconstruction]\nMode=Performance\n\n",
                "[Logging]\nLevel=2\nDirectory=dlssg_sm86\\logs\n",
            )
        );
    }

    #[test]
    fn dlss_int8_ini_enables_the_package_frame_generation_when_asked() {
        let ini = dlss_int8_ini("Auto-INT8", "Mixed", true);
        assert!(ini.contains("[General]\nEnabled=1\n"), "{ini}");
    }

    #[test]
    fn dlssg_result_accepts_ok_and_out_of_vram_warning() {
        use super::{RESULT_OK, RESULT_WARN_OUT_OF_VRAM, dlssg_result_ok};
        assert!(dlssg_result_ok(RESULT_OK));
        assert!(dlssg_result_ok(RESULT_WARN_OUT_OF_VRAM));
        assert!(!dlssg_result_ok(24)); // eErrorExceptionHandler
        assert!(!dlssg_result_ok(1));
    }

    #[test]
    fn dlssg_rearm_fails_without_streamline() {
        assert!(super::api().is_none());
        assert_eq!(super::dlssg_rearm(2), None);
    }

    #[test]
    fn dynamic_mfg_noise_filter_matches_only_harmless_status_1() {
        use super::is_dynamic_mfg_noise;
        assert!(is_dynamic_mfg_noise(
            "[16-55-06][streamline][error][tid:544]rsync.cpp:660[setDynamicMFGParams] RSYNC: setDynamicMFGParams failed with status 1"
        ));
        assert!(!is_dynamic_mfg_noise(
            "[16-55-06][streamline][warn][tid:544]d3d12.cpp:1427[waitCPUFence] Wait on gpu fence timed out after 500ms"
        ));
        assert!(!is_dynamic_mfg_noise("setDynamicMFGParams failed with status 2"));
    }
}
