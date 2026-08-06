use cocoa::{
    base::{NO, YES, id},
    quartzcore::AutoresizingMask,
};
use foreign_types::ForeignType;
use gpui::{DevicePixels, Scene, Size, WindowId};
use gpui_wgpu::{GpuContext, WgpuRenderer, WgpuSurfaceConfig};
use metal::{CAMetalLayer, MTLPixelFormat};
use objc::{msg_send, sel, sel_impl};
use raw_window_handle::{
    AppKitWindowHandle, DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle,
    RawWindowHandle, WindowHandle,
};
use std::{cell::RefCell, collections::HashMap, ffi::c_void, fmt, ptr::NonNull, sync::Arc};

pub(crate) type Context = GpuContext;

#[derive(Clone)]
pub struct SharedWgpuContext {
    pub device: Arc<gpui_wgpu::wgpu::Device>,
    pub queue: Arc<gpui_wgpu::wgpu::Queue>,
    pub external_textures: gpui_wgpu::ExternalTextureRegistry,
}

thread_local! {
    static SHARED_CONTEXTS: RefCell<HashMap<WindowId, SharedWgpuContext>> = RefCell::default();
}

pub fn shared_wgpu_context(window_id: WindowId) -> Option<SharedWgpuContext> {
    SHARED_CONTEXTS.with(|contexts| contexts.borrow().get(&window_id).cloned())
}

pub(crate) struct Renderer {
    inner: WgpuRenderer,
    layer: metal::MetalLayer,
    window_id: WindowId,
}

#[derive(Clone)]
struct AppKitViewHandle(NonNull<c_void>);

impl fmt::Debug for AppKitViewHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("AppKitViewHandle").field(&self.0).finish()
    }
}

// SAFETY: GPUI creates, uses, and drops this handle on AppKit's main thread. The
// Send + Sync bounds are required by wgpu's surface target but do not move the NSView.
unsafe impl Send for AppKitViewHandle {}
unsafe impl Sync for AppKitViewHandle {}

impl HasWindowHandle for AppKitViewHandle {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let raw = RawWindowHandle::AppKit(AppKitWindowHandle::new(self.0));
        // SAFETY: the NSView outlives the Renderer stored by its MacWindowState.
        Ok(unsafe { WindowHandle::borrow_raw(raw) })
    }
}

impl HasDisplayHandle for AppKitViewHandle {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Ok(DisplayHandle::appkit())
    }
}

pub(crate) unsafe fn new_renderer(
    context: Context,
    window_id: WindowId,
    _native_window: *mut c_void,
    native_view: *mut c_void,
    bounds: Size<f32>,
    transparent: bool,
) -> Renderer {
    let layer = metal::MetalLayer::new();
    layer.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
    layer.set_opaque(!transparent);
    layer.set_maximum_drawable_count(3);
    unsafe {
        let _: () = msg_send![&*layer, setAllowsNextDrawableTimeout: NO];
        let _: () = msg_send![&*layer, setNeedsDisplayOnBoundsChange: true];
        let _: () = msg_send![
            &*layer,
            setAutoresizingMask: AutoresizingMask::WIDTH_SIZABLE | AutoresizingMask::HEIGHT_SIZABLE
        ];
    }

    let native_view = NonNull::new(native_view).expect("GPUI NSView must not be null");
    unsafe {
        let view = native_view.as_ptr() as id;
        let _: () = msg_send![view, setLayer: &*layer];
        let _: () = msg_send![view, setWantsLayer: YES];
    }
    let window = AppKitViewHandle(native_view);
    let config = WgpuSurfaceConfig {
        size: Size {
            width: DevicePixels(bounds.width.ceil() as i32),
            height: DevicePixels(bounds.height.ceil() as i32),
        },
        transparent,
        preferred_present_mode: None,
    };
    let context_for_export = context.clone();
    let inner = WgpuRenderer::new(context, &window, config, None)
        .unwrap_or_else(|error| panic!("create GPUI wgpu renderer on AppKit: {error:#}"));
    let external_textures = inner.external_textures();
    let gpu = context_for_export.borrow();
    let gpu = gpu.as_ref().expect("wgpu context initialized");
    SHARED_CONTEXTS.with(|contexts| {
        contexts.borrow_mut().insert(
            window_id,
            SharedWgpuContext {
                device: gpu.device.clone(),
                queue: gpu.queue.clone(),
                external_textures,
            },
        );
    });
    Renderer {
        inner,
        layer,
        window_id,
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        SHARED_CONTEXTS.with(|contexts| {
            contexts.borrow_mut().remove(&self.window_id);
        });
    }
}

impl Renderer {
    pub(crate) fn layer(&self) -> Option<&metal::MetalLayerRef> {
        Some(self.layer.as_ref())
    }

    pub(crate) fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer.as_ptr()
    }

    pub(crate) fn sprite_atlas(&self) -> &Arc<gpui_wgpu::WgpuAtlas> {
        self.inner.sprite_atlas()
    }

    pub(crate) fn set_presents_with_transaction(&mut self, enabled: bool) {
        self.layer.set_presents_with_transaction(enabled);
    }

    pub(crate) fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        self.inner.update_drawable_size(size);
    }

    pub(crate) fn update_transparency(&mut self, transparent: bool) {
        self.layer.set_opaque(!transparent);
        self.inner.update_transparency(transparent);
    }

    pub(crate) fn draw(&mut self, scene: &Scene) {
        self.inner.draw(scene);
    }

    pub(crate) fn destroy(&mut self) {
        SHARED_CONTEXTS.with(|contexts| {
            contexts.borrow_mut().remove(&self.window_id);
        });
        self.inner.destroy();
    }
}
