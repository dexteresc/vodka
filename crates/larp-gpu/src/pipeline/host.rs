//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`larp_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, OnceLock, RwLock};

use larp_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use larp_shader::emit::host::PipelineDesc;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR};

use super::{Shader, Translated};
use crate::host::host;

#[path = "compiler_guard.rs"]
pub(crate) mod compiler_guard;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
    described: OnceLock<Box<str>>,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            described: OnceLock::new(),
        }
    }
}

impl GraphicsState {
    /// Whether this pipeline draws depth-tested color world geometry that is
    /// safe to compile asynchronously on background workers while skipping
    /// draws for 1–2 frames. Depth-only passes (`NumRenderTargets == 0`, e.g.
    /// static shadow-cache cascades and shadow maps) stay synchronous so the
    /// shadow cache never commits with dropped casters for the first 15–30 s
    /// of play; fullscreen lighting, post-processing, and UI also stay
    /// synchronous.
    pub(crate) fn is_depth_tested_geometry(&self) -> bool {
        self.depth.DepthEnable.as_bool()
            && self.depth_format != DXGI_FORMAT_UNKNOWN
            && self.targets.NumRenderTargets > 0
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

// Adapted from hodenbaer #1498 (8ebc2323) and TokyoMkt #1043 via CGBJ/VIctory.
/// Both pixel outputs feed RT0 when a blend factor uses source 1.
fn dual_source(t: &D3D12_RENDER_TARGET_BLEND_DESC) -> bool {
    t.BlendEnable.as_bool()
        && [t.SrcBlend, t.DestBlend, t.SrcBlendAlpha, t.DestBlendAlpha]
            .into_iter()
            .any(|factor| {
                matches!(
                    factor,
                    D3D12_BLEND_SRC1_COLOR
                        | D3D12_BLEND_INV_SRC1_COLOR
                        | D3D12_BLEND_SRC1_ALPHA
                        | D3D12_BLEND_INV_SRC1_ALPHA
                )
            })
}

/// The console ignores blending on integer targets. The world enables it
/// on an `R8_UINT` target, which causes vkd3d-proton to reject the pipeline
/// with `E_INVALIDARG`. Expand shared blend descriptions so we can disable
/// blending on those targets while preserving the other targets' settings.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    let mut host = *blend;
    if (0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        if !per_target {
            host.IndependentBlendEnable = true.into();
            host.RenderTarget = [blend.RenderTarget[0]; 8];
        }
        for i in 0..count {
            if integer_format(targets.RTFormats[i]) {
                host.RenderTarget[i].BlendEnable = false.into();
            }
        }
    } else if count == 1 && per_target && dual_source(&blend.RenderTarget[0]) {
        // D3D12 can reject a dual-source PSO if even an unbound target
        // still enables blending. Keep RT0 and the title's cache key intact.
        for target in &mut host.RenderTarget[1..] {
            target.BlendEnable = false.into();
        }
    }
    host
}

impl GraphicsState {
    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // Invalidate before reading or returning early so a caller's failed
        // or partial update can never leave a stale cached description.
        self.described.take();
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    /// Cached across calls for the current state.
    pub(crate) fn describe(&self) -> &str {
        self.described.get_or_init(|| self.format_description().into_boxed_str())
    }

    fn format_description(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::with_capacity(512);
        let bounds = if self.depth_bounds { " depth-bounds" } else { "" };
        let _ = write!(
            out,
            "{:?} {} {:?} {:?}{bounds} [",
            self.blend, self.sample_mask, self.rasterizer, self.depth,
        );
        let mut input = String::with_capacity(64);
        for (i, (e, name)) in self.inputs.iter().zip(&self.names).enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            input.clear();
            let _ = write!(
                input,
                "{name:?} {} {} {} {} {} {}",
                e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
            );
            let _ = write!(out, "{input:?}");
        }
        let _ = write!(
            out,
            "] {} {} {:?} {} {:?}",
            self.strip_cut.0, self.topology.0, self.targets, self.depth_format.0, self.samples
        );
        out
    }

    #[cfg(test)]
    fn describe_legacy(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    /// The targets it draws to, as text: their formats and the depth
    /// format (`make::listed`'s choice of quad mask variants).
    pub(crate) fn target_set(&self) -> String {
        format!("{:?} {}", self.targets, self.depth_format.0)
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                next[slot] = offset + bytes;
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// Groups per-vertex inputs by slot in layout order. D3D12 input layouts
/// have at most 32 elements, so both endpoints fit in a byte.
fn input_layout(mut inputs: Vec<Input>) -> (Arc<[Input]>, [(u8, u8); 32]) {
    inputs.retain(|input| !input.per_instance);
    inputs.sort_by_key(|input| input.slot);
    let mut ranges = [(0, 0); 32];
    let mut cursor = 0;
    for (slot, range) in ranges.iter_mut().enumerate() {
        let start = cursor;
        while cursor < inputs.len() && inputs[cursor].slot == slot as u32 {
            cursor += 1;
        }
        *range = (start as u8, cursor as u8);
    }
    (inputs.into(), ranges)
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// How a `RECTANGLES` (`TOPO(19)`) pipeline turns each 3-vertex console
/// rectangle into two triangles on the host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RectMode {
    /// Not a rectangle pipeline, or falls back to CPU vertex-buffer expansion.
    None,
    /// Completed in a host geometry stage (`larp_shader::emit::rect_list_gs`):
    /// draws go out as 3 vertices per rectangle.
    GeometryShader,
    /// Completed directly in a zero-GS vertex shader replacement: no GS stage
    /// is attached and `draw` / `indirect` expand counts `3 -> 6` vertices per
    /// rectangle into a native `TRIANGLELIST`.
    ExpandTriangles,
}

/// Vertex shader hashes whose replacement (`shaders/replace/<hash>.vertex.hlsl`)
/// expands each console 3-vertex rectangle into 6 triangle-list vertices without
/// a geometry shader, reading only system values (`SV_VertexID`/`SV_InstanceID`).
/// Sorted for binary search.
const ZERO_GS_RECT_VS: &[&str] = &[
    "1d7b30217b395cd8", // tiled-lighting TOPO(19) VS
    "23f70fe3863757dc", // tiled-lighting TOPO(19) VS
    "25ebc92075b62822", // tiled-lighting TOPO(19) VS
    "72c739b61097456d", // tiled-lighting TOPO(19) VS
    "e732a8b4bea4c0dd", // VS_TileGridDefaultPass (DoF composite)
];

/// Parsed DXBC `ISG1`/`OSG1` signature element for zero-GS compatibility checks.
struct DxbcSigElem<'a> {
    name: &'a [u8],
    index: u32,
    sys_val: u32,
    mask: u8,
    rw_mask: u8,
}

/// Parses a DXBC `ISG1`/`OSG1` part into its signature elements.
fn parse_dxbc_sig(part: &[u8]) -> Option<Vec<DxbcSigElem<'_>>> {
    let u32_at = |at: usize| -> Option<u32> {
        let bytes: [u8; 4] = part.get(at..at + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    };
    let count = u32_at(0)? as usize;
    let base = u32_at(4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base.checked_add(32usize.checked_mul(i)?)?;
        let name_at = u32_at(at + 4)? as usize;
        let name = part.get(name_at..)?.split(|&b| b == 0).next()?;
        out.push(DxbcSigElem {
            name,
            index: u32_at(at + 8)?,
            sys_val: u32_at(at + 12)?,
            mask: *part.get(at + 24)?,
            rw_mask: *part.get(at + 25)?,
        });
    }
    Some(out)
}

/// Whether a `RECTANGLES` (`TOPO(19)`) pipeline can bypass `rect_list_gs` and
/// run in `RectMode::ExpandTriangles`:
/// - the vertex shader is in [`ZERO_GS_RECT_VS`] and its replacement is active;
/// - the replacement VS reads zero vertex-buffer inputs (`ISG1` has only
///   system values) and exports `SV_Position`;
/// - the pixel shader (if present) does not require `SV_PrimitiveID`,
///   `SV_Barycentrics`, or `AttributeAtVertex` (`SFI0` bit 17 = `0x2_0000`),
///   and every non-system-value input it reads is exported by the VS.
fn zero_gs_rect_eligible(vs_hash: &str, vs_replaced: bool, vs_dxil: &[u8], ps_dxil: Option<&[u8]>) -> bool {
    if !vs_replaced || ZERO_GS_RECT_VS.binary_search(&vs_hash).is_err() {
        return false;
    }
    let Ok(vs) = larp_shader::Container::parse(vs_dxil) else {
        return false;
    };
    // Confirm the replacement VS reads no IA vertex buffer inputs.
    if let Some(isg) = vs.part(larp_shader::FourCC::ISG1) {
        let Some(inputs) = parse_dxbc_sig(isg.data) else {
            return false;
        };
        if inputs.iter().any(|e| e.sys_val == 0) {
            return false;
        }
    }
    let Some(osg) = vs.part(larp_shader::FourCC::OSG1).and_then(|p| parse_dxbc_sig(p.data)) else {
        return false;
    };
    // D3D_NAME_POSITION == 1.
    if !osg.iter().any(|e| e.sys_val == 1) {
        return false;
    }
    let Some(ps_bytes) = ps_dxil else {
        return true;
    };
    let Ok(ps) = larp_shader::Container::parse(ps_bytes) else {
        return false;
    };
    // D3D_SHADER_REQUIRES_BARYCENTRICS (covers SV_Barycentrics and AttributeAtVertex).
    const D3D_SHADER_REQUIRES_BARYCENTRICS: u32 = 0x2_0000;
    if let Some(sfi) = ps.part(larp_shader::FourCC::SFI0) {
        let Some(flags) = sfi.data.get(0..4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes) else {
            return false;
        };
        if flags & D3D_SHADER_REQUIRES_BARYCENTRICS != 0 {
            return false;
        }
    }
    if let Some(isg) = ps.part(larp_shader::FourCC::ISG1) {
        let Some(inputs) = parse_dxbc_sig(isg.data) else {
            return false;
        };
        for inp in inputs {
            // Reject SV_PrimitiveID (7) and SV_Barycentrics (23): splitting one
            // rectangle into two triangles changes primitive ID and barycentrics.
            if inp.sys_val == 7 || inp.sys_val == 23 {
                return false;
            }
            if inp.sys_val == 0 && inp.rw_mask != 0 {
                let matched = osg.iter().any(|o| {
                    o.sys_val == 0
                        && o.index == inp.index
                        && o.name.eq_ignore_ascii_case(inp.name)
                        && (o.mask & inp.mask) == inp.mask
                });
                if !matched {
                    return false;
                }
            }
        }
    }
    true
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    /// Promoted static table CBVs: (table root parameter, table entry index, ours).
    pub(crate) promoted_cbvs: Vec<(u8, u32, u32)>,
    /// Promoted static constant-offset table buffer SRVs:
    /// `(srv_idx 0..15, table root parameter, table entry index, max_bytes, ours)`.
    pub(crate) promoted_srvs: Vec<(u8, u8, u32, u32, u32)>,
    /// Tier-3 promoted 1-DWORD descriptor-table SRVs (`space2`):
    /// `(raw_shift_idx_or_ff, table root parameter, table entry index, encoded_shape, ours)`.
    pub(crate) promoted_table_srvs: Vec<(u8, u8, u32, u8, u32)>,
    /// The bundle of promoted table SRVs: several views behind one root
    /// descriptor table (`HostShader::promoted_bundle`).
    pub(crate) promoted_bundle: Option<BundlePlan>,
    /// Promoted sampler tables: `(table root parameter, first sampler of
    /// the table, count, ours)`.
    pub(crate) promoted_samplers: Vec<(u8, u32, u8, u32)>,
    /// Promoted table UAVs (single-entry table when count == 1):
    /// `(raw_shift_idx_or_ff, table root parameter, table entry index, encoded_shape, ours)`.
    pub(crate) promoted_table_uavs: Vec<(u8, u8, u32, u8, u32)>,
    /// Bundled promoted table UAVs (`u<first>..`, space2, count >= 2): one 1-DWORD table.
    pub(crate) promoted_uav_bundle: Option<BundlePlan>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The program walks structures by the sites table
    /// (`larp_shader::emit::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    pub(crate) quad: bool,
    /// The stage fell back to the unreplaced translation after D3D12 refused
    /// a pipeline that used a shader replacement (`Shader::unreplaced_translated`).
    pub(crate) fallback: bool,
    /// Whether it runs its translation with nothing promoted and no
    /// replacement (`Shader::unpromoted_translated`) for the sun-tile
    /// guard or a pipeline layout fallback.
    pub(crate) lean: bool,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Arc<Plan>,
}

/// A stage's bundle of promoted table SRVs or UAVs: one root descriptor table
/// of `count` views in consecutive registers.
pub(crate) struct BundlePlan {
    /// Our root parameter.
    pub(crate) param: u32,
    /// The descriptors of its range.
    pub(crate) count: u8,
    /// Its views: `(descriptor of the range, raw_shift_idx_or_ff, table root
    /// parameter, table entry index, encoded_shape)`.
    pub(crate) entries: Vec<(u8, u8, u8, u32, u8)>,
}

/// The range flags of promoted table SRVs of `shapes` (DXIL shapes, the
/// integer bit masked off): the views' data is static while a table is set
/// unless a stage of the pipeline stores, and the bounds checks of raw and
/// typed buffer views (shapes 11, 10) are kept, so that no driver takes a
/// buffer view for an unbounded root descriptor.
pub(crate) fn table_srv_range_flags(
    shapes: impl IntoIterator<Item = u8>,
    any_stage_stores: bool,
) -> D3D12_DESCRIPTOR_RANGE_FLAGS {
    let data_flag = if any_stage_stores {
        D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
    } else {
        D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
    };
    if shapes.into_iter().any(|shape| matches!(shape & 0x7F, 10 | 11)) {
        data_flag | D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS
    } else {
        data_flag
    }
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<larp_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<larp_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<larp_shader::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

impl Plan {
    pub(super) fn of(t: &Translated) -> Plan {
        use larp_shader::RootType;
        use larp_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table).copied().collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for v in host.slot_views.iter().filter(|v| v.0 == slot && v.1 != larp_shader::emit::EVERY_ENTRY) {
                            let at = v.1 as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (v.1 % 64);
                        }
                        bits
                    },
                    every_slot: host.slot_views.contains(&(slot, larp_shader::emit::EVERY_ENTRY)),
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            table_used,
            tables,
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        if self.lean {
            self.shader.unpromoted_translated(self.quad)
        } else if self.quad {
            self.shader.quad_translated()
        } else if self.fallback {
            self.shader.unreplaced_translated()
        } else {
            self.shader.translated()
        }
        .expect("host pipelines are made from translated shaders")
    }
}

/// Allocated once per host PSO only when tracing is enabled. First use is
/// scoped to State::bind, independent of any prebind during creation.
pub(crate) struct BindTrace {
    pub(crate) blob: String,
    pub(crate) threshold_us: u64,
    pub(crate) prewarmed: bool,
    first: AtomicU8,
}

fn parse_bind_trace_us(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse().ok()).unwrap_or(0)
}

impl BindTrace {
    fn new(blob: String) -> Option<Box<Self>> {
        static US: OnceLock<u64> = OnceLock::new();
        let us = *US.get_or_init(|| parse_bind_trace_us(std::env::var("LARP_PSO_BIND_TRACE_US").ok().as_deref()));
        Self::with_threshold(blob, us)
    }

    fn with_threshold(blob: String, threshold_us: u64) -> Option<Box<Self>> {
        (threshold_us != 0).then(|| Box::new(Self {
            blob,
            threshold_us,
            prewarmed: false,
            first: AtomicU8::new(0),
        }))
    }

    /// Only the first caller marks completion. A shorter overlapping bind
    /// must not cause later callers to report a repeat while it is still in
    /// progress. This byte publishes no other data, so relaxed ordering suffices.
    pub(crate) fn measure(&self, set_pipeline: impl FnOnce()) -> (&'static str, u64) {
        const UNSEEN: u8 = 0;
        const BINDING: u8 = 1;
        const DONE: u8 = 2;
        let previous = if self.first.load(Relaxed) == DONE {
            DONE
        } else {
            self.first.compare_exchange(UNSEEN, BINDING, Relaxed, Relaxed).unwrap_or_else(|state| state)
        };
        let start = std::time::Instant::now();
        set_pipeline();
        let elapsed_us = start.elapsed().as_micros() as u64;
        let class = match previous {
            UNSEEN => {
                self.first.store(DONE, Relaxed);
                "first"
            }
            BINDING => "concurrent_first",
            _ => "repeat",
        };
        (class, elapsed_us)
    }
}

pub(crate) struct HostPipeline {
    pub(crate) bind_trace: Option<Box<BindTrace>>,
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Pre-cast `IUnknown` handles so `State::bind` skips COM `QueryInterface` per switch (`larpcity/larp#4234`).
    pub(crate) pso_unk: Option<windows::core::IUnknown>,
    pub(crate) root_unk: Option<windows::core::IUnknown>,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Arc<[Input]>,
    pub(crate) input_ranges: [(u8, u8); 32],
    /// How `RECTANGLES` (`TOPO(19)`) draws are completed on the host:
    /// geometry stage (`rect_list_gs`), zero-GS vertex expansion
    /// (`ExpandTriangles`), or CPU fallback (`None`).
    pub(crate) rects: RectMode,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: Arc<str>,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// A quad mask variant (`super::quad_pipeline`) of a title pipeline with
    /// no pixel stage, which it was given (`super::quad_mask_stage`).
    pub(crate) quad_stage: bool,
    /// What the card's time spent in it goes under (`crate::cardzones::pipeline`): made at its
    /// first mark and kept for the run.
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
    /// Precomputed `(root_param, dword_index)` for `USER_GROUP_BASE` on compute pipelines.
    pub(crate) group_base: Option<(u32, u32)>,
}

/// The sun-tile depth pass and classifier can misclassify whole 16x16 tiles
/// with promoted bindings across GPU vendors (#2206, #2436, #2516). Select
/// the unpromoted translation before building both the binding plan and the
/// PSO. Shader hashes are stored as lowercase BLAKE3 prefixes by
/// `shared_shader`.
fn sun_tile_lean_compute_guard(shaders: &[Arc<Shader>]) -> bool {
    const SUN_TILE_HASHES: [&str; 2] = ["2f03a2df10503cef", "9991e29feaa26e3e"];
    matches!(shaders, [cs] if cs.stage == "compute" && SUN_TILE_HASHES.contains(&cs.hash.as_str()))
}

/// Skinning and RT-list compute shaders that hang on NVIDIA under vkd3d-proton
/// with promoted bindings (6/6 identical device-loss submissions in the
/// skinning + RT-build list). Route only these compute shaders through
/// unpromoted bindings on NVIDIA; zero full shader rebuild and full
/// promoted-binding FPS everywhere else.
fn nvidia_rt_list_lean_compute_guard(shaders: &[Arc<Shader>], host_nvidia: bool) -> bool {
    const NVIDIA_RT_LIST_HASHES: [&str; 15] = [
        "3cf39f4495b908d0",
        "4518151afe8c6c09",
        "8f9eb68d0c6dd5cf",
        "969c1cef8b783b39",
        "e30970f1727063fd",
        "dd24ff46af3ae6ee",
        "82a2ad6d07417d36",
        "e06a21f3cea46973",
        "b5a672a450b321e2",
        "72f552f4553fb5f9",
        "48426bae580a080c",
        "904e7a51e3fab26c",
        "90a0692af4320129",
        "f16876929fa64f9f",
        "cb90a66c7fe122aa",
    ];
    host_nvidia
        && matches!(shaders, [cs] if cs.stage == "compute" && NVIDIA_RT_LIST_HASHES.contains(&cs.hash.as_str()))
}

/// Retry only an invalid layout that still has promotions to remove.
/// A lean build cannot take this path again.
fn retry_lean(can_reduce: bool, error: &windows::core::Error) -> bool {
    can_reduce && error.code() == windows::Win32::Foundation::E_INVALIDARG
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        let sun_tile = sun_tile_lean_compute_guard(shaders);
        let nvidia_rt_list = nvidia_rt_list_lean_compute_guard(shaders, larp_shader::emit::host_nvidia());
        let lean = sun_tile || nvidia_rt_list;
        if sun_tile {
            static LOGGED: std::sync::Once = std::sync::Once::new();
            LOGGED.call_once(|| {
                tracing::info!(?shaders, "sun-tile guard active: using unpromoted bindings");
            });
        } else if nvidia_rt_list {
            static LOGGED: std::sync::Once = std::sync::Once::new();
            LOGGED.call_once(|| {
                tracing::info!(?shaders, "NVIDIA RT-list compute guard active: using unpromoted bindings");
            });
        }
        Self::build(shaders, g, quad, false, lean)
    }

    /// With `fallback`, replaced stages run their translation instead; with
    /// `lean`, every stage including a quad mask variant runs its translation with
    /// nothing promoted.
    fn build(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
        fallback: bool,
        lean: bool,
    ) -> Option<HostPipeline> {
        let _zone = larp_tracy::zone!("host pipeline", "{shaders:?}");
        // For the report when the host device is removed: what this thread
        // has on disk from here on.
        super::blobs::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first)?),
            _ => None,
        };
        // Each stage, and whether it runs its program's quad mask variant.
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, false),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad)));
            stages.extend(quad_stage.as_ref().map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        fn translation(s: &Shader, quad: bool, fallback: bool, lean: bool) -> Option<&Translated> {
            if lean {
                s.unpromoted_translated(quad)
            } else if quad {
                s.quad_translated()
            } else if fallback && s.translated().is_some_and(|t| t.replaced) {
                s.unreplaced_translated()
            } else {
                s.translated()
            }
        }
        let can_fallback = !fallback
            && !lean
            && stages.iter().any(|&(s, _, q)| !q && s.translated().is_some_and(|t| t.replaced));
        for &(s, _, quad) in &stages {
            translation(s, quad, fallback, lean)?;
        }
        let mut dxils: Vec<Option<Arc<[u8]>>> =
            stages.iter().map(|&(s, _, quad)| s.dxil_bytes_for(quad, fallback, lean)).collect();
        if dxils.iter().any(Option::is_none) {
            tracing::warn!(?shaders, "host pipeline: shader DXIL unavailable");
            return None;
        }
        if let Some(ms) = mesh.filter(|_| dxils.len() == 2) {
            let original = translation(ms, false, fallback, lean)?;
            if !original.replaced && !ms.container.is_empty() {
                let linked = larp_shader::emit::link_mesh(
                    &ms.container, dxils[0].as_deref()?, dxils[1].as_deref()?, lean,
                );
                match linked {
                    Ok(None) => {}
                    Ok(Some(mut linked)) => {
                        let bytes = std::mem::take(&mut linked.dxil);
                        if linked != original.host {
                            return refuse("linked mesh binding ABI changed", shaders);
                        }
                        dxils[0] = Some(Arc::from(bytes));
                        let (ps, _, masked) = stages[1];
                        let pixel = translation(ps, masked, fallback, lean)?;
                        if !pixel.replaced && !ps.container.is_empty() {
                            let mut compact = larp_shader::emit::link_pixel(&ps.container, masked, lean)
                                .map_err(|e| tracing::warn!(?shaders, %e, "pixel signature link failed")).ok()?;
                            let bytes = std::mem::take(&mut compact.dxil);
                            if compact != pixel.host {
                                return refuse("linked pixel binding ABI changed", shaders);
                            }
                            dxils[1] = Some(Arc::from(bytes));
                        }
                    }
                    Err(error) => {
                        tracing::warn!(?shaders, %error, "mesh signature link failed");
                        return None;
                    }
                }
            }
        }
        if compute.is_none() && g.is_none() {
            return refuse("graphics state not kept (plain description)", shaders);
        }
        let host = host()?;
        let any_stage_stores = stages
            .iter()
            .any(|&(s, _, quad)| translation(s, quad, fallback, lean).is_none_or(|t| t.stores));
        // System root SRVs bound to the same GPU VA in every stage (the heap's
        // shifts/strides tables and the title-memory directory): when both
        // stages of a graphics pipeline declare one, share a single root
        // parameter (`SHADER_VISIBILITY_ALL`, bounded by the `DENY_*` flags) to
        // shrink the root signature and skip duplicate root-view binds.
        let is_shared_sys_srv = |slot: u8| {
            slot == larp_shader::emit::SLOT_SHIFTS
                || slot == larp_shader::emit::SLOT_STRIDES
                || slot == larp_shader::emit::SLOT_MEMORY
        };
        let both_use_sys_srv = |slot: u8| -> bool {
            compute.is_none()
                && stages.len() >= 2
                && is_shared_sys_srv(slot)
                && stages.iter().all(|&(s, _, q)| {
                    translation(s, q, fallback, lean).is_some_and(|tr| tr.host.root_srvs.contains(&slot))
                })
        };
        let mut shared_sys_srvs: Vec<(u8, u32)> = Vec::new();

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        // Where the driver keeps the static samplers (`super::samplers`).
        let mut places: Vec<u8> = Vec::new();
        let mut bound = Vec::new();
        for &(shader, visibility, quad) in &stages {
            let translated = translation(shader, quad, fallback, lean)?;
            let t = &translated.host;
            let stage_fallback =
                fallback && !quad && !lean && shader.translated().is_some_and(|t| t.replaced);
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                promoted_cbvs: Vec::new(),
                promoted_srvs: Vec::new(),
                promoted_table_srvs: Vec::new(),
                promoted_bundle: None,
                promoted_samplers: Vec::new(),
                promoted_table_uavs: Vec::new(),
                promoted_uav_bundle: None,
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                walks_listed: !t.root_srvs.iter().any(|&s| larp_shader::emit::sites::is_rtas_slot(s))
                    && u64::from_str_radix(&shader.hash, 16).is_ok_and(larp_shader::emit::sites::listed),
                heap_structures: !stage_fallback
                    && !lean
                    && crate::shader_replace::heap_structures(&shader.hash),
                quad,
                fallback: stage_fallback,
                lean,
                plan: translated.plan(),
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // A one-view table: the title's root UAVs, a view of
                    // the buffer's host copy whose size bounds the shader's
                    // writes, and our table lists (`SLOT_TABLES`), which the
                    // view of the scratch chunk bounds. Everything else is a
                    // root descriptor: the title's root SRVs and constant
                    // views, at their bytes in the host copy
                    // (`crate::draw`), and ours (the tables of strides and
                    // of raw view shifts, the directory of title memory by
                    // address and its fault notes, ray tracing's).
                    let tabled = if uav {
                        !(slot == larp_shader::emit::SLOT_FAULTS
                            || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                            || crate::rt::is_positions_slot(slot))
                    } else {
                        kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == larp_shader::emit::SLOT_TABLES
                    };
                    if tabled {
                        // Descriptors for both `SLOT_TABLES` and root UAV
                        // one-view tables are written before
                        // `Set*RootDescriptorTable` and held in `self.dynamic`
                        // until GPU execution finishes (never volatile). For
                        // `SLOT_TABLES`, the scratch chunk is CPU-written
                        // before `ExecuteCommandLists` and read-only on the
                        // GPU, unlocking scalar/uniform constant-cache loads
                        // on NVIDIA Ampere.
                        let range_flags = if uav {
                            D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                        } else {
                            D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                        };
                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: range_flags,
                            OffsetInDescriptorsFromTableStart: 0,
                        }));
                        let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    if kind == D3D12_ROOT_PARAMETER_TYPE_SRV && both_use_sys_srv(slot) {
                        if let Some(&(_, param)) = shared_sys_srvs.iter().find(|&&(s, _)| s == slot) {
                            out.push((slot, param));
                            continue;
                        }
                        let param = params.len() as u32;
                        shared_sys_srvs.push((slot, param));
                        out.push((slot, param));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: kind,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                    ShaderRegister: u32::from(slot),
                                    RegisterSpace: ROOT_CBV_SPACE,
                                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                },
                            },
                            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                        });
                        continue;
                    }
                    let desc_flags = if kind == D3D12_ROOT_PARAMETER_TYPE_CBV {
                        D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                    } else if kind == D3D12_ROOT_PARAMETER_TYPE_SRV {
                        if is_shared_sys_srv(slot) {
                            // CPU-written asynchronously while GPU executes.
                            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                        } else if larp_shader::emit::sites::is_rtas_slot(slot) || !any_stage_stores {
                            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                        } else {
                            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                        }
                    } else {
                        D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                    };
                    let param_idx = params.len() as u32;
                    if kind == D3D12_ROOT_PARAMETER_TYPE_CBV
                        && slot >= larp_shader::emit::PROMOTED_CBV_BASE
                        && let Some(&(_, table_slot, entry)) =
                            t.promoted_cbvs.iter().find(|&&(b_reg, _, _)| b_reg == slot)
                    {
                        stage.promoted_cbvs.push((table_slot, entry, param_idx));
                    } else if kind == D3D12_ROOT_PARAMETER_TYPE_SRV
                        && slot >= larp_shader::emit::PROMOTED_SRV_BASE
                        && slot < larp_shader::emit::sites::SLOT_RTAS
                        && let Some(&(_, table_slot, entry, max_bytes)) =
                            t.promoted_srvs.iter().find(|&&(t_reg, _, _, _)| t_reg == slot)
                    {
                        stage.promoted_srvs.push((
                            slot - larp_shader::emit::PROMOTED_SRV_BASE,
                            table_slot,
                            entry,
                            max_bytes,
                            param_idx,
                        ));
                    } else {
                        out.push((slot, param_idx));
                    }
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: desc_flags,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            // The promoted table SRVs with a table each, then the bundle's
            // (`HostShader::table_srv_split`).
            let (own_tables, bundled) = t.table_srv_split();
            for &(t_reg, table_slot, entry, encoded_shape) in own_tables {
                let range_flags = table_srv_range_flags([encoded_shape], any_stage_stores);
                ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                    NumDescriptors: 1,
                    BaseShaderRegister: u32::from(t_reg),
                    RegisterSpace: larp_shader::emit::PROMOTED_TABLE_SRV_SPACE,
                    Flags: range_flags,
                    OffsetInDescriptorsFromTableStart: 0,
                }));
                let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                let shift_idx = if encoded_shape == 11 {
                    15u8.saturating_sub(t_reg)
                } else {
                    0xFF
                };
                stage
                    .promoted_table_srvs
                    .push((shift_idx, table_slot, entry, encoded_shape, params.len() as u32));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            NumDescriptorRanges: 1,
                            pDescriptorRanges: range,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            // The bundle: one range over the registers of its views.
            if let Some((first_reg, count)) = t.bundle_range() {
                ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                    NumDescriptors: u32::from(count),
                    BaseShaderRegister: u32::from(first_reg),
                    RegisterSpace: larp_shader::emit::PROMOTED_TABLE_SRV_SPACE,
                    Flags: table_srv_range_flags(bundled.iter().map(|e| e.3), any_stage_stores),
                    OffsetInDescriptorsFromTableStart: 0,
                }));
                let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                stage.promoted_bundle = Some(BundlePlan {
                    param: params.len() as u32,
                    count,
                    entries: bundled
                        .iter()
                        .map(|&(t_reg, table_slot, entry, encoded_shape)| {
                            let shift_idx = if encoded_shape == 11 {
                                15u8.saturating_sub(t_reg)
                            } else {
                                0xFF
                            };
                            (t_reg - first_reg, shift_idx, table_slot, entry, encoded_shape)
                        })
                        .collect(),
                });
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            NumDescriptorRanges: 1,
                            pDescriptorRanges: range,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            // The promoted sampler tables: volatile descriptors in the host sampler heap.
            for &(s_reg, table_slot, first, count) in &t.promoted_samplers {
                ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                    NumDescriptors: u32::from(count),
                    BaseShaderRegister: u32::from(s_reg),
                    RegisterSpace: larp_shader::emit::PROMOTED_TABLE_SRV_SPACE,
                    Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE,
                    OffsetInDescriptorsFromTableStart: 0,
                }));
                let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                stage.promoted_samplers.push((table_slot, first, count, params.len() as u32));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            NumDescriptorRanges: 1,
                            pDescriptorRanges: range,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            // The promoted table UAVs (textures, typed buffers, and raw buffers).
            if t.promoted_table_uavs.len() == 1 {
                let (u_reg, table_slot, entry, encoded_shape) = t.promoted_table_uavs[0];
                let flags = if matches!(encoded_shape & 0x3F, 10 | 11) {
                    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                        | D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS
                } else {
                    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                };
                ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                    NumDescriptors: 1,
                    BaseShaderRegister: u32::from(u_reg),
                    RegisterSpace: larp_shader::emit::PROMOTED_TABLE_SRV_SPACE,
                    Flags: flags,
                    OffsetInDescriptorsFromTableStart: 0,
                }));
                let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                let shift_idx = if (encoded_shape & 0x3F) == 11 {
                    15u8.saturating_sub(t.raw_uav_shift_base).saturating_sub(u_reg)
                } else {
                    0xFF
                };
                stage
                    .promoted_table_uavs
                    .push((shift_idx, table_slot, entry, encoded_shape, params.len() as u32));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            NumDescriptorRanges: 1,
                            pDescriptorRanges: range,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            } else if t.promoted_table_uavs.len() >= 2 {
                let first_u = t.promoted_table_uavs.iter().map(|e| e.0).min().unwrap_or(0);
                let last_u = t.promoted_table_uavs.iter().map(|e| e.0).max().unwrap_or(0);
                let count = last_u.checked_sub(first_u)?.checked_add(1)?;
                let has_buf = t
                    .promoted_table_uavs
                    .iter()
                    .any(|e| matches!(e.3 & 0x3F, 10 | 11));
                let flags = if has_buf {
                    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                        | D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS
                } else {
                    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                };
                ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                    NumDescriptors: u32::from(count),
                    BaseShaderRegister: u32::from(first_u),
                    RegisterSpace: larp_shader::emit::PROMOTED_TABLE_SRV_SPACE,
                    Flags: flags,
                    OffsetInDescriptorsFromTableStart: 0,
                }));
                let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                stage.promoted_uav_bundle = Some(BundlePlan {
                    param: params.len() as u32,
                    count,
                    entries: t
                        .promoted_table_uavs
                        .iter()
                        .map(|&(u_reg, table_slot, entry, encoded_shape)| {
                            let shift_idx = if (encoded_shape & 0x3F) == 11 {
                                15u8.saturating_sub(t.raw_uav_shift_base).saturating_sub(u_reg)
                            } else {
                                0xFF
                            };
                            (u_reg - first_u, shift_idx, table_slot, entry, encoded_shape)
                        })
                        .collect(),
                });
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            NumDescriptorRanges: 1,
                            pDescriptorRanges: range,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            places.extend(super::samplers::places(&host.device, &t.static_samplers));
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        let has_pixel = stages.iter().any(|&(_, vis, _)| vis == D3D12_SHADER_VISIBILITY_PIXEL);
        let zero_gs_rect = compute.is_none()
            && mesh.is_none()
            && g.is_some_and(|g| g.topology.0 == RECTANGLES)
            && stages.first().is_some_and(|&(vs_shader, _, vs_quad)| {
                let Some(vs_t) = translation(vs_shader, vs_quad, fallback, lean) else {
                    return false;
                };
                let ps_dxil = dxils.get(1).and_then(|o| o.as_deref());
                zero_gs_rect_eligible(&vs_shader.hash, vs_t.replaced, dxils[0].as_deref().unwrap_or(&[]), ps_dxil)
            });
        let has_inputs =
            compute.is_none() && mesh.is_none() && !zero_gs_rect && g.is_some_and(|g| !g.inputs.is_empty());
        let flags = root_flags(compute.is_some(), mesh.is_some(), has_pixel, has_inputs, host.mesh_shaders());
        let root_dwords = root_param_dwords(&params);
        let can_reduce = !lean && bound.iter().any(|stage| stage.translated().host.has_promotions());
        if root_dwords > larp_shader::emit::ROOT_SIGNATURE_DWORDS
            && can_reduce
            && larp_shader::emit::root_budget_guard()
        {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(
                    ?shaders,
                    root_dwords,
                    "host root signature: its stages' parameters pass 64 DWORDs with promoted bindings, the pipeline \
                     is made from the translations without them (said once)"
                );
            }
            return Self::build(shaders, g, quad, fallback, true);
        }
        if root_dwords > larp_shader::emit::ROOT_SIGNATURE_DWORDS {
            return refuse("root signature still exceeds 64 DWORDs", shaders);
        }
        let (root, root_blob) = match root_signature(&host.device, &params, &samplers, flags) {
            Ok(root) => root,
            Err(e) if can_fallback => {
                tracing::warn!(
                    error = %e,
                    ?shaders,
                    "host root signature: refused with a shader replacement, retrying with the translation"
                );
                return Self::build(shaders, g, quad, true, lean);
            }
            Err(e) if retry_lean(can_reduce, &e) => {
                tracing::warn!(
                    error = %e,
                    ?shaders,
                    root_dwords,
                    quad,
                    samplers = samplers.len(),
                    "host root signature: retrying invalid layout without promotions"
                );
                return Self::build(shaders, g, quad, fallback, true);
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    ?shaders,
                    root_dwords,
                    quad,
                    lean,
                    samplers = samplers.len(),
                    "host root signature: refused"
                );
                return None;
            }
        };
        // The driver may reject the layout only when it sees the shader.
        // Keep the same retry order for compute, mesh and graphics PSOs.
        let rejected = |kind: &str, error: windows::core::Error| {
            if super::blobs::passed_over() {
                return None;
            }
            host.log_messages();
            if can_fallback {
                tracing::warn!(%error, ?shaders, kind, "host pipeline: retrying without shader replacements");
                Self::build(shaders, g, quad, true, lean)
            } else if retry_lean(can_reduce, &error) {
                tracing::warn!(%error, ?shaders, kind, root_dwords, quad, "host pipeline: retrying without promotions");
                Self::build(shaders, g, quad, fallback, true)
            } else {
                tracing::warn!(%error, ?shaders, kind, "host pipeline: refused");
                None
            }
        };
        // Only names the cached blobs from here on.
        let root_blob: Cow<'_, [u8]> = if places.is_empty() {
            Cow::Borrowed(&root_blob)
        } else {
            let mut combined = Vec::with_capacity(root_blob.len() + places.len());
            combined.extend_from_slice(&root_blob);
            combined.extend_from_slice(&places);
            Cow::Owned(combined)
        };
        let code = |i: usize| {
            dxils.get(i).and_then(|o| o.as_deref()).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |bytes| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
            )
        };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::blobs::name("compute", &root_blob, &[code_bytes(&code(0))], "");
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let made = super::blobs::pipeline(
                &name,
                "compute",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |attempt| unsafe {
                    let desc = with_cached(&desc, attempt.cached, |d, c| d.CachedPSO = c);
                    attempt.create(PipelineDesc::Compute(&host.device, &desc))
                },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => return rejected("compute", e),
            };
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let group_base = bound.first().and_then(|stage| {
                let (param, _) = stage.user_data?;
                let base = larp_shader::RootType::Other(larp_shader::emit::USER_GROUP_BASE);
                let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
                Some((param, word.index))
            });
            let pso_unk = pso.cast::<windows::core::IUnknown>().ok();
            let root_unk = root.cast::<windows::core::IUnknown>().ok();
            return Some(HostPipeline {
                bind_trace: BindTrace::new(name),
                compute: true,
                mesh: false,
                pso,
                root,
                pso_unk,
                root_unk,
                stages: bound,
                name: format!("{shaders:?}").into(),
                slots: 0,
                inputs: Arc::from([]),
                input_ranges: [(0, 0); 32],
                rects: RectMode::None,
                state: String::new(),
                samples: 1,
                sample_mask: u32::MAX,
                quad_stage: false,
                card_name: std::sync::OnceLock::new(),
                group_base,
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
                         at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let state: Cow<'_, str> = if quad {
            Cow::Owned(format!("{} quad mask", g.describe()))
        } else {
            Cow::Borrowed(g.describe())
        };
        if mesh.is_some() {
            // "triangles": the stream names its topology (`mesh_pipeline`).
            let name = super::blobs::name(
                "mesh triangles",
                &root_blob,
                &[code_bytes(&code(0)), code_bytes(&code(1))],
                &state,
            );
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let pso = match mesh_pipeline(&host.device, &root, code(0), code(1), g, sample_mask, depth_bounds, &name) {
                Ok(pso) => pso,
                Err(e) => return rejected("mesh", e),
            };
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let pso_unk = pso.cast::<windows::core::IUnknown>().ok();
            let root_unk = root.cast::<windows::core::IUnknown>().ok();
            return Some(HostPipeline {
                bind_trace: BindTrace::new(name),
                compute: false,
                mesh: true,
                pso,
                root,
                pso_unk,
                root_unk,
                stages: bound,
                name: format!("{shaders:?}").into(),
                slots: 0,
                inputs: Arc::from([]),
                input_ranges: [(0, 0); 32],
                rects: RectMode::None,
                state: String::new(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                quad_stage: quad_stage.is_some(),
                card_name: std::sync::OnceLock::new(),
                group_base: None,
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made — unless a zero-GS vertex replacement is active and
        // expands each rectangle directly into two CCW triangles (`3 -> 6`
        // vertices), eliminating NVIDIA Ampere's GS VPC/serializer overhead.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES && !zero_gs_rect {
            let vs = dxils[0].as_deref()?;
            match larp_shader::emit::rect_list_gs(vs, dxils.get(1).and_then(|o| o.as_deref())) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back"),
            }
        } else if zero_gs_rect {
            tracing::debug!(?shaders, "host pipeline: zero-GS TOPO(19) rectangle expansion active");
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: if zero_gs_rect {
                D3D12_INPUT_LAYOUT_DESC::default()
            } else {
                D3D12_INPUT_LAYOUT_DESC {
                    pInputElementDescs: g.inputs.as_ptr(),
                    NumElements: g.inputs.len() as u32,
                }
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage or zero-GS rectangle expansion
        // has a name of its own on disk; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::blobs::name(
                "graphics rectangles",
                &root_blob,
                &[code_bytes(&code(0)), code_bytes(&code(1)), &gs[..]],
                &state,
            ),
            None if zero_gs_rect => super::blobs::name(
                "graphics rectangles zero-gs",
                &root_blob,
                &[code_bytes(&code(0)), code_bytes(&code(1))],
                &state,
            ),
            None => super::blobs::name(
                "graphics",
                &root_blob,
                &[code_bytes(&code(0)), code_bytes(&code(1))],
                &state,
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::blobs::pipeline(
                name,
                "graphics",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |attempt| unsafe {
                    let desc = with_cached(desc, attempt.cached, |d, c| d.CachedPSO = c);
                    attempt.create(PipelineDesc::Graphics(&host.device, &desc))
                },
            )
        };
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        tracing::trace!(?shaders, "host pipeline: creating");
        let mut blob = name(rect_gs.as_ref());
        let mut made = make(&desc, &blob);
        if made.is_err() && super::blobs::passed_over() {
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            return None;
        }
        if made.is_err() && rect_gs.is_some() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            blob = name(None);
            made = make(&desc, &blob);
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => return rejected("graphics", e),
        };
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        let (inputs, input_ranges) = input_layout(if zero_gs_rect { Vec::new() } else { g.elements() });
        let pso_unk = pso.cast::<windows::core::IUnknown>().ok();
        let root_unk = root.cast::<windows::core::IUnknown>().ok();
        Some(HostPipeline {
            bind_trace: BindTrace::new(blob),
            compute: false,
            mesh: false,
            pso,
            root,
            pso_unk,
            root_unk,
            stages: bound,
            name: format!("{shaders:?}").into(),
            slots: if zero_gs_rect { 0 } else { g.slots() },
            inputs,
            input_ranges,
            rects: if zero_gs_rect {
                RectMode::ExpandTriangles
            } else if rect_gs.is_some() {
                RectMode::GeometryShader
            } else {
                RectMode::None
            },
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            quad_stage: quad_stage.is_some(),
            card_name: std::sync::OnceLock::new(),
            group_base: None,
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::blobs::pipeline(
        name,
        kind,
        |attempt| match attempt.cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { attempt.create(PipelineDesc::Stream(&device, &desc)) },
            Some(_) => {
                let mut with = Cached {
                    // SAFETY: subobjects of plain data and borrowed
                    // pointers, copied bit for bit and never dropped.
                    stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                    cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(attempt.cached)),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                // SAFETY: as above; the cached blob outlives the call.
                unsafe { attempt.create(PipelineDesc::Stream(&device, &desc)) }
            }
        },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name, "graphics")
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// The bytes of shader code (none for an absent stage).
fn code_bytes<'a>(code: &'a D3D12_SHADER_BYTECODE) -> &'a [u8] {
    if code.pShaderBytecode.is_null() {
        return &[];
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }
}

/// Root signature flags tailored to the active stages of the pipeline.
/// Denying unused stages lets NVIDIA's driver omit per-stage root-argument
/// state updates and avoid IA setup on mesh or input-less vertex draws.
fn root_flags(
    compute: bool,
    mesh: bool,
    has_pixel: bool,
    has_inputs: bool,
    mesh_shaders: bool,
) -> D3D12_ROOT_SIGNATURE_FLAGS {
    let mut flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    if compute {
        return flags;
    }
    flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS;
    if mesh {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS;
    } else {
        if has_inputs {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        }
        if mesh_shaders {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS
                | D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS;
        }
    }
    if !has_pixel {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS;
    }
    flags
}

#[derive(Debug, Hash, PartialEq, Eq)]
enum RootParamKey {
    Constants { reg: u32, space: u32, count: u32, vis: i32 },
    Descriptor { kind: i32, reg: u32, space: u32, flags: i32, vis: i32 },
    Table1 { range_type: i32, reg: u32, space: u32, count: u32, flags: i32, vis: i32 },
}

#[derive(Hash, PartialEq, Eq)]
struct StaticSamplerKey {
    filter: i32,
    address: [i32; 3],
    mip_lod_bias: u32,
    max_anisotropy: u32,
    comparison: i32,
    border: i32,
    min_lod: u32,
    max_lod: u32,
    reg: u32,
    space: u32,
    vis: i32,
}

#[derive(Hash, PartialEq, Eq)]
struct RootKey {
    device: usize,
    flags: i32,
    params: Vec<RootParamKey>,
    samplers: Vec<StaticSamplerKey>,
}

struct CachedRoot(ID3D12RootSignature, Arc<[u8]>);
// SAFETY: D3D12 root signatures are immutable, free-threaded COM objects.
unsafe impl Send for CachedRoot {}
// SAFETY: as above.
unsafe impl Sync for CachedRoot {}

static ROOT_CACHE: RwLock<Option<HashMap<RootKey, CachedRoot>>> = RwLock::new(None);

fn root_key(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> RootKey {
    let params = params
        .iter()
        .map(|p| {
            // SAFETY: union arm matches `p.ParameterType`; single-range tables
            // point to live `D3D12_DESCRIPTOR_RANGE1` owned by our caller.
            unsafe {
                match p.ParameterType {
                    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                        let c = p.Anonymous.Constants;
                        RootParamKey::Constants {
                            reg: c.ShaderRegister,
                            space: c.RegisterSpace,
                            count: c.Num32BitValues,
                            vis: p.ShaderVisibility.0,
                        }
                    }
                    D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                        let t = p.Anonymous.DescriptorTable;
                        let r = *t.pDescriptorRanges;
                        RootParamKey::Table1 {
                            range_type: r.RangeType.0,
                            reg: r.BaseShaderRegister,
                            space: r.RegisterSpace,
                            count: r.NumDescriptors,
                            flags: r.Flags.0,
                            vis: p.ShaderVisibility.0,
                        }
                    }
                    kind => {
                        let d = p.Anonymous.Descriptor;
                        RootParamKey::Descriptor {
                            kind: kind.0,
                            reg: d.ShaderRegister,
                            space: d.RegisterSpace,
                            flags: d.Flags.0,
                            vis: p.ShaderVisibility.0,
                        }
                    }
                }
            }
        })
        .collect();
    let samplers = samplers
        .iter()
        .map(|s| StaticSamplerKey {
            filter: s.Filter.0,
            address: [s.AddressU.0, s.AddressV.0, s.AddressW.0],
            mip_lod_bias: s.MipLODBias.to_bits(),
            max_anisotropy: s.MaxAnisotropy,
            comparison: s.ComparisonFunc.0,
            border: s.BorderColor.0,
            min_lod: s.MinLOD.to_bits(),
            max_lod: s.MaxLOD.to_bits(),
            reg: s.ShaderRegister,
            space: s.RegisterSpace,
            vis: s.ShaderVisibility.0,
        })
        .collect();
    RootKey { device: device.as_raw() as usize, flags: flags.0, params, samplers }
}

/// The size of a root signature of `params`, in DWORDs: a value of root
/// constants one, a root descriptor two (a GPU address), a descriptor table
/// one. D3D12 allows 64 (`larp_shader::emit::ROOT_SIGNATURE_DWORDS`).
pub(crate) fn root_param_dwords(params: &[D3D12_ROOT_PARAMETER1]) -> u32 {
    params
        .iter()
        .map(|p| match p.ParameterType {
            // SAFETY: the union's member the parameter's type names.
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => unsafe { p.Anonymous.Constants.Num32BitValues },
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
            _ => 2,
        })
        .sum()
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> windows::core::Result<(ID3D12RootSignature, Arc<[u8]>)> {
    let key = root_key(device, params, samplers, flags);
    if let Some(cached) = ROOT_CACHE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&key))
    {
        return Ok((cached.0.clone(), cached.1.clone()));
    }
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: flags,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    let (root, bytes) = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("host root signature: not serialized: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        (device.CreateRootSignature(0, bytes)?, Arc::<[u8]>::from(bytes))
    };
    let mut cache = ROOT_CACHE.write().unwrap_or_else(|e| e.into_inner());
    let entry = cache.get_or_insert_with(HashMap::new).entry(key).or_insert_with(|| CachedRoot(root, bytes));
    Ok((entry.0.clone(), entry.1.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guard_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
        Arc::new(Shader {
            stage,
            hash: hash.to_owned(),
            cull: false,
            container: Vec::new(),
            builder_spilled: OnceLock::new(),
            compile_started: Default::default(),
            translated: OnceLock::new(),
            unreplaced: OnceLock::new(),
            quad: OnceLock::new(),
        })
    }

    #[test]
    fn sun_tile_compute_guard_applies_across_vendors() {
        for hash in ["2f03a2df10503cef", "9991e29feaa26e3e"] {
            let shaders = [guard_shader("compute", hash)];
            assert!(sun_tile_lean_compute_guard(&shaders));
        }
    }

    #[test]
    fn nvidia_rt_list_compute_guard_targets_only_rt_list_compute_on_nvidia() {
        for hash in [
            "3cf39f4495b908d0",
            "4518151afe8c6c09",
            "8f9eb68d0c6dd5cf",
            "969c1cef8b783b39",
            "e30970f1727063fd",
            "dd24ff46af3ae6ee",
            "82a2ad6d07417d36",
            "e06a21f3cea46973",
            "b5a672a450b321e2",
            "72f552f4553fb5f9",
            "48426bae580a080c",
            "904e7a51e3fab26c",
            "90a0692af4320129",
            "f16876929fa64f9f",
            "cb90a66c7fe122aa",
        ] {
            assert!(nvidia_rt_list_lean_compute_guard(&[guard_shader("compute", hash)], true));
            assert!(!nvidia_rt_list_lean_compute_guard(&[guard_shader("compute", hash)], false));
            assert!(!nvidia_rt_list_lean_compute_guard(&[guard_shader("pixel", hash)], true));
        }
        assert!(!nvidia_rt_list_lean_compute_guard(&[guard_shader("compute", "deadbeef00000000")], true));
    }

    #[test]
    fn sun_tile_compute_guard_excludes_other_pipelines() {
        let other = [guard_shader("compute", "2f03a2df10503cee")];
        assert!(!sun_tile_lean_compute_guard(&other));
        for stage in ["vertex", "pixel", "mesh"] {
            for hash in ["2f03a2df10503cef", "9991e29feaa26e3e"] {
                assert!(!sun_tile_lean_compute_guard(&[guard_shader(stage, hash)]));
            }
        }
    }

    #[test]
    fn invalid_pso_can_retry_only_while_promotions_remain() {
        use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
        assert!(retry_lean(true, &E_INVALIDARG.into()));
        assert!(!retry_lean(false, &E_INVALIDARG.into()));
        assert!(!retry_lean(true, &E_OUTOFMEMORY.into()));
    }

    // hodenbaer's #1498 controls for TokyoMkt's #1043 (CGBJ/VIctory).
    #[test]
    fn dual_source_blending_disables_only_unused_independent_targets() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.blend.IndependentBlendEnable = true.into();
        for target in &mut g.blend.RenderTarget {
            target.BlendEnable = true.into();
        }
        assert_eq!(host_blend(&g.blend, &g.targets), g.blend);
        for (field, factor) in [
            (0, D3D12_BLEND_SRC1_COLOR),
            (1, D3D12_BLEND_INV_SRC1_COLOR),
            (2, D3D12_BLEND_SRC1_ALPHA),
            (3, D3D12_BLEND_INV_SRC1_ALPHA),
        ] {
            let mut blend = g.blend;
            let t = &mut blend.RenderTarget[0];
            match field {
                0 => t.SrcBlend = factor,
                1 => t.DestBlend = factor,
                2 => t.SrcBlendAlpha = factor,
                _ => t.DestBlendAlpha = factor,
            }
            let mut expected = blend;
            for target in &mut expected.RenderTarget[1..] {
                target.BlendEnable = false.into();
            }
            let host = host_blend(&blend, &g.targets);
            assert_eq!(host, expected);
            assert_eq!(host_blend(&host, &g.targets), host);
        }
    }

    #[test]
    fn dual_source_blending_preserves_other_states_and_integer_rules() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.blend.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC1_COLOR;
        g.blend.RenderTarget[1].BlendEnable = true.into();
        g.blend.IndependentBlendEnable = true.into();
        assert_eq!(host_blend(&g.blend, &g.targets), g.blend);
        g.blend.RenderTarget[0].BlendEnable = true.into();
        g.blend.IndependentBlendEnable = false.into();
        assert_eq!(host_blend(&g.blend, &g.targets), g.blend);
        g.blend.IndependentBlendEnable = true.into();
        g.targets.RTFormats[1] = DXGI_FORMAT_R8G8B8A8_UNORM;
        for n in [0, 2] {
            g.targets.NumRenderTargets = n;
            assert_eq!(host_blend(&g.blend, &g.targets), g.blend);
        }
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8_UINT;
        let mut expected = g.blend;
        expected.RenderTarget[0].BlendEnable = false.into();
        assert_eq!(host_blend(&g.blend, &g.targets), expected);

        // A shared blend for mixed integer and normalized targets on vkd3d-proton.
        g.targets.NumRenderTargets = 2;
        g.blend.IndependentBlendEnable = false.into();
        g.blend.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        let host = host_blend(&g.blend, &g.targets);
        assert!(host.IndependentBlendEnable.as_bool());
        assert!(!host.RenderTarget[0].BlendEnable.as_bool());
        assert_eq!(host.RenderTarget[1], g.blend.RenderTarget[0]);
    }

    #[test]
    fn pso_bind_trace_requires_a_positive_microsecond_threshold() {
        for raw in [None, Some(""), Some("  "), Some("0"), Some("-1"), Some("1.5"), Some("18446744073709551616")] {
            assert!(BindTrace::with_threshold(String::new(), parse_bind_trace_us(raw)).is_none(), "{raw:?}");
        }
        let trace = BindTrace::with_threshold("blob".into(), parse_bind_trace_us(Some(" 123\r"))).unwrap();
        assert_eq!(trace.threshold_us, 123);
        assert_eq!(trace.blob, "blob");
        assert!(!trace.prewarmed);
    }

    #[test]
    fn pso_bind_trace_distinguishes_first_overlap_and_repeat_per_object() {
        let mut trace = BindTrace::with_threshold("same".into(), u64::MAX).unwrap();
        trace.prewarmed = true;
        let (class, _) = trace.measure(|| {
            std::thread::scope(|scope| {
                let other = scope.spawn(|| trace.measure(|| {}).0);
                assert_eq!(other.join().unwrap(), "concurrent_first");
            });
            assert_eq!(trace.measure(|| {}).0, "concurrent_first");
        });
        assert_eq!(class, "first");
        // Even an unreported first bind counts, including on a prewarmed PSO.
        assert_eq!(trace.measure(|| {}).0, "repeat");
        let recreated = BindTrace::with_threshold("same".into(), 1).unwrap();
        assert_eq!(recreated.measure(|| {}).0, "first");
    }

    #[test]
    fn root_flags_deny_unused_stages() {
        let cs = root_flags(true, false, false, false, true);
        assert_eq!(
            cs,
            D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
        );

        let ms_ps = root_flags(false, true, true, false, true);
        assert_eq!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_eq!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_eq!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);

        let vs_only = root_flags(false, false, false, false, true);
        assert_eq!(vs_only & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(vs_only & D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(vs_only & D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);

        let vs_ia = root_flags(false, false, true, true, true);
        assert_ne!(vs_ia & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_eq!(vs_ia & D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(vs_ia & D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
    }

    #[test]
    fn serialize_mesh_and_shared_sys_srv_root_signature() {
        let range = D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: u32::from(larp_shader::emit::SLOT_TABLES),
            RegisterSpace: ROOT_CBV_SPACE,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let params = [
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: USER_DATA_SPACE,
                        Num32BitValues: 8,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_MESH,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_MESH,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: u32::from(larp_shader::emit::SLOT_SHIFTS),
                        RegisterSpace: ROOT_CBV_SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let mut flags = root_flags(false, true, true, false, true);
        // The test executable uses the system serializer. Older Windows 10
        // versions support mesh visibility but reject SM 6.6 heap indexing.
        // Probe those two flags alone so an invalid mesh layout still fails.
        let heap_flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
            | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
        let probe = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { Flags: heap_flags, ..Default::default() },
            },
        };
        // SAFETY: the empty signature has no parameter or sampler pointers to follow.
        if let Err(e) = unsafe { D3D12SerializeVersionedRootSignature(&probe, &mut None, None) } {
            assert_eq!(e.code(), windows::Win32::Foundation::E_INVALIDARG);
            flags &= !heap_flags;
        }
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: flags,
                },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        // SAFETY: live stack description with valid pointers.
        let res = unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) };
        assert!(res.is_ok(), "root signature serialization failed: {res:?}");
        assert!(blob.is_some());
    }

    /// Builds a minimal DXBC container holding the given `(fourcc, data)` parts.
    fn dxbc_container(parts: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
        let header_len = 32 + 4 * parts.len();
        let mut offsets = Vec::with_capacity(parts.len());
        let mut body = Vec::new();
        for (fourcc, data) in parts {
            offsets.push((header_len + body.len()) as u32);
            body.extend_from_slice(fourcc);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        let total = (header_len + body.len()) as u32;
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&total.to_le_bytes());
        out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&body);
        out
    }

    /// Builds an `ISG1`/`OSG1` part from `(name, index, sys_val, mask, rw_mask)`.
    fn sig_part(elems: &[(&[u8], u32, u32, u8, u8)]) -> Vec<u8> {
        let base = 8u32;
        let mut strings_off = base + 32 * elems.len() as u32;
        let mut out = Vec::new();
        out.extend_from_slice(&(elems.len() as u32).to_le_bytes());
        out.extend_from_slice(&base.to_le_bytes());
        let mut string_buf = Vec::new();
        for (i, &(name, index, sys_val, mask, rw_mask)) in elems.iter().enumerate() {
            let name_at = strings_off + string_buf.len() as u32;
            string_buf.extend_from_slice(name);
            string_buf.push(0);
            out.extend_from_slice(&0u32.to_le_bytes()); // stream
            out.extend_from_slice(&name_at.to_le_bytes());
            out.extend_from_slice(&index.to_le_bytes());
            out.extend_from_slice(&sys_val.to_le_bytes());
            out.extend_from_slice(&3u32.to_le_bytes()); // float32
            out.extend_from_slice(&(i as u32).to_le_bytes()); // register
            out.push(mask);
            out.push(rw_mask);
            out.extend_from_slice(&[0u8; 2]);
            out.extend_from_slice(&0u32.to_le_bytes()); // min precision
        }
        strings_off = strings_off.wrapping_add(0);
        let _ = strings_off;
        out.extend_from_slice(&string_buf);
        out
    }

    #[test]
    fn zero_gs_rect_vs_table_is_sorted() {
        assert!(ZERO_GS_RECT_VS.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn zero_gs_rect_eligibility_and_ps_incompatibility_checks() {
        let vs_tile = dxbc_container(&[
            (*b"ISG1", sig_part(&[(b"SV_VertexID", 0, 6, 1, 1), (b"SV_InstanceID", 0, 8, 1, 1)])),
            (*b"OSG1", sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"TEXCOORD", 0, 0, 0x3, 0x3)])),
        ]);
        let vs_with_vb = dxbc_container(&[
            (*b"ISG1", sig_part(&[(b"POSITION", 0, 0, 0x7, 0x3), (b"SV_VertexID", 0, 6, 1, 1)])),
            (*b"OSG1", sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"TEXCOORD", 0, 0, 0x3, 0x3)])),
        ]);
        let ps_uv = dxbc_container(&[(
            *b"ISG1",
            sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"TEXCOORD", 0, 0, 0x3, 0x3)]),
        )]);
        let ps_pos_only = dxbc_container(&[(*b"ISG1", sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf)]))]);
        let ps_prim_id = dxbc_container(&[(
            *b"ISG1",
            sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"SV_PrimitiveID", 0, 7, 1, 1)]),
        )]);
        let ps_bary = dxbc_container(&[(
            *b"ISG1",
            sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"SV_Barycentrics", 0, 23, 0x7, 0x7)]),
        )]);
        let ps_attr_at_vert = dxbc_container(&[
            (*b"ISG1", sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf)])),
            (*b"SFI0", 0x2_0000u64.to_le_bytes().to_vec()),
        ]);
        let ps_missing_attr = dxbc_container(&[(
            *b"ISG1",
            sig_part(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"TEXCOORD", 1, 0, 0x3, 0x3)]),
        )]);

        assert!(zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_uv)));
        assert!(zero_gs_rect_eligible("25ebc92075b62822", true, &vs_tile, Some(&ps_pos_only)));
        assert!(zero_gs_rect_eligible("1d7b30217b395cd8", true, &vs_tile, None));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", false, &vs_tile, Some(&ps_uv)));
        assert!(!zero_gs_rect_eligible("0000000000000000", true, &vs_tile, Some(&ps_uv)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_with_vb, Some(&ps_uv)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_prim_id)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_bary)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_attr_at_vert)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_missing_attr)));
    }

    #[test]
    fn depth_tested_geometry_classifies_world_and_shadow_passes() {
        // Default has DepthEnable=true but DXGI_FORMAT_UNKNOWN -> fullscreen/no-depth pass (sync).
        let mut g = GraphicsState::default();
        assert!(!g.is_depth_tested_geometry());

        // Depth-only / shadow pass (NumRenderTargets = 0, D32_FLOAT) -> sync so static shadow caches never drop casters.
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        assert!(!g.is_depth_tested_geometry());

        // Depth-tested world geometry (NumRenderTargets = 1, D32_FLOAT) -> async.
        g.targets.NumRenderTargets = 1;
        assert!(g.is_depth_tested_geometry());

        // Fullscreen lighting / post-process / UI with DepthEnable=false -> sync.
        g.depth.DepthEnable = false.into();
        assert!(!g.is_depth_tested_geometry());
    }

    fn push_input(g: &mut GraphicsState, name: &str, index: u32, format: DXGI_FORMAT, slot: u32, offset: u32) {
        let cname = CString::new(name).unwrap();
        g.names.push(cname);
        let ptr = g.names.last().unwrap().as_ptr();
        g.inputs.push(D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(ptr.cast()),
            SemanticIndex: index,
            Format: format,
            InputSlot: slot,
            AlignedByteOffset: offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        });
    }

    fn feed_subobject<T: Copy>(g: &mut GraphicsState, kind: u32, data: T) -> bool {
        let mut buf = vec![0u8; 4 + std::mem::size_of::<T>()];
        buf[..4].copy_from_slice(&kind.to_ne_bytes());
        unsafe {
            buf.as_mut_ptr().add(4).cast::<T>().write_unaligned(data);
            g.read(kind, buf.as_ptr())
        }
    }

    fn feed_input_layout(g: &mut GraphicsState, elements: Option<&[D3D12_INPUT_ELEMENT_DESC]>) -> bool {
        #[repr(C)]
        struct InputLayoutSubobject {
            kind: u32,
            _pad: u32,
            layout: D3D12_INPUT_LAYOUT_DESC,
        }
        let layout = match elements {
            Some(elements) => D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: elements.as_ptr(),
                NumElements: elements.len() as u32,
            },
            None => D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: std::ptr::null(),
                NumElements: 0,
            },
        };
        let subobject = InputLayoutSubobject { kind: 12, _pad: 0, layout };
        unsafe { g.read(12, std::ptr::from_ref(&subobject).cast()) }
    }

    #[test]
    fn graphics_state_describe_matches_legacy_format() {
        let default_state = GraphicsState::default();
        assert_eq!(default_state.describe(), default_state.describe_legacy());

        let mut custom = GraphicsState::default();
        custom.depth_bounds = true;
        custom.sample_mask = 0x0F0F_00FF;
        custom.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        custom.depth.DepthEnable = false.into();
        custom.targets.NumRenderTargets = 2;
        custom.targets.RTFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        custom.targets.RTFormats[1] = DXGI_FORMAT_R8G8B8A8_UNORM;
        custom.depth_format = DXGI_FORMAT_D32_FLOAT;
        custom.samples = DXGI_SAMPLE_DESC { Count: 4, Quality: 1 };
        custom.strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF;
        custom.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        push_input(&mut custom, "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0);
        assert_eq!(custom.describe(), custom.describe_legacy());

        push_input(&mut custom, "TEXCOORD", 1, DXGI_FORMAT_R16G16_FLOAT, 1, 12);
        push_input(&mut custom, "COLOR\"SPECIAL", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0, 24);
        custom.described.take();
        assert_eq!(custom.describe(), custom.describe_legacy());
        assert_eq!(custom.describe().as_ptr(), custom.describe().as_ptr());
    }

    #[test]
    fn graphics_state_read_invalidates_cached_describe() {
        let mut state = GraphicsState::default();
        let initial = state.describe().to_owned();
        assert_eq!(initial, state.describe_legacy());

        assert!(feed_subobject(&mut state, 9, 0x0F0F_00FFu32));
        let after_mask = state.describe().to_owned();
        assert_ne!(after_mask, initial);
        assert_eq!(after_mask, state.describe_legacy());

        assert!(feed_subobject(&mut state, 14, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0));
        let after_topology = state.describe().to_owned();
        assert_ne!(after_topology, after_mask);
        assert_eq!(after_topology, state.describe_legacy());

        let mut depth1 = state.depth1();
        depth1.DepthBoundsTestEnable = true.into();
        depth1.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        assert!(feed_subobject(&mut state, 21, depth1));
        let after_depth = state.describe().to_owned();
        assert_ne!(after_depth, after_topology);
        assert_eq!(after_depth, state.describe_legacy());

        let name = CString::new("POSITION").unwrap();
        let elements = [D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }];
        assert!(feed_input_layout(&mut state, Some(&elements)));
        let after_inputs = state.describe().to_owned();
        assert_ne!(after_inputs, after_depth);
        assert_eq!(after_inputs, state.describe_legacy());
        assert_eq!(state.describe().as_ptr(), state.describe().as_ptr());
    }

    #[test]
    fn graphics_state_read_unknown_kind_after_mutation_invalidates_describe() {
        let mut state = GraphicsState::default();
        let initial = state.describe().to_owned();
        assert_eq!(initial, state.describe_legacy());

        assert!(feed_subobject(&mut state, 17, DXGI_SAMPLE_DESC { Count: 4, Quality: 1 }));
        assert!(!feed_subobject(&mut state, 999, 0u32));
        let after_unknown = state.describe().to_owned();
        assert_ne!(after_unknown, initial);
        assert_eq!(after_unknown, state.describe_legacy());

        assert!(feed_subobject(&mut state, 13, D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF.0));
        assert!(!feed_input_layout(&mut state, None));
        let after_null_layout = state.describe().to_owned();
        assert_ne!(after_null_layout, after_unknown);
        assert_eq!(after_null_layout, state.describe_legacy());
    }

    #[test]
    fn table_srv_range_flags_keep_buffer_bounds_checks() {
        let fixed = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE;
        let volatile = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
        let bounds = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS;
        for (shapes, stores, want) in [
            (&[2u8][..], false, fixed),
            (&[2][..], true, volatile),
            (&[0x82, 7, 4][..], false, fixed),
            (&[11][..], false, fixed | bounds),
            (&[10][..], true, volatile | bounds),
            (&[0x8A][..], false, fixed | bounds),
            (&[2, 5, 0x8A, 7][..], true, volatile | bounds),
            (&[][..], false, fixed),
        ] {
            assert_eq!(table_srv_range_flags(shapes.iter().copied(), stores), want, "{shapes:?} {stores}");
        }
        let all = table_srv_range_flags([2, 10, 11], true) | table_srv_range_flags([2, 10, 11], false);
        assert_eq!(all & D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE, D3D12_DESCRIPTOR_RANGE_FLAG_NONE);
        assert_eq!(all & D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC, D3D12_DESCRIPTOR_RANGE_FLAG_NONE);
    }

    #[test]
    fn root_param_dwords_count_as_d3d12_does() {
        let range = D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 24,
            BaseShaderRegister: 0,
            RegisterSpace: larp_shader::emit::PROMOTED_TABLE_SRV_SPACE,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let constants = |n: u32| D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: n },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let descriptor = |kind| D3D12_ROOT_PARAMETER1 {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 1,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let table = |r: &D3D12_DESCRIPTOR_RANGE1| D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: r },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        assert_eq!(root_param_dwords(&[]), 0);
        let params = [
            constants(20),
            descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV),
            descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV),
            descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV),
            table(&range),
            table(&range),
        ];
        assert_eq!(root_param_dwords(&params), 20 + 2 + 2 + 2 + 1 + 1);
        let full = [constants(60), descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV), descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV)];
        assert_eq!(root_param_dwords(&full), larp_shader::emit::ROOT_SIGNATURE_DWORDS);
        let over = [constants(60), descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV), descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV), table(&range)];
        assert!(root_param_dwords(&over) > larp_shader::emit::ROOT_SIGNATURE_DWORDS);
    }

    #[test]
    fn root_key_distinguishes_table_descriptor_counts() {
        let r1 = D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 20,
            RegisterSpace: larp_shader::emit::PROMOTED_TABLE_SRV_SPACE,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let r14 = D3D12_DESCRIPTOR_RANGE1 { NumDescriptors: 14, ..r1 };
        let k1 = RootParamKey::Table1 {
            range_type: r1.RangeType.0,
            reg: r1.BaseShaderRegister,
            space: r1.RegisterSpace,
            count: r1.NumDescriptors,
            flags: r1.Flags.0,
            vis: D3D12_SHADER_VISIBILITY_ALL.0,
        };
        let k14 = RootParamKey::Table1 {
            range_type: r14.RangeType.0,
            reg: r14.BaseShaderRegister,
            space: r14.RegisterSpace,
            count: r14.NumDescriptors,
            flags: r14.Flags.0,
            vis: D3D12_SHADER_VISIBILITY_ALL.0,
        };
        assert_ne!(k1, k14);
    }
}
