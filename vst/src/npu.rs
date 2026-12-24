//! The matrix units. OpenVINO's C library is taken from the installed piano (its path is in Contents/Resources/openvino.txt);
//! without it, or without an NPU, the plug-in computes the same FM on the CPU.
use std::ffi::{c_char, c_void, CStr, CString};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
pub const T: usize = 160;
pub const K: usize = 256;
const N: usize = 256;
const SLOTS: usize = 3;
type P = *mut c_void;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(name: *const u16, file: P, flags: u32) -> P;
    fn GetProcAddress(m: P, name: *const c_char) -> P;
    fn GetModuleHandleExW(flags: u32, at: *const u16, m: *mut P) -> i32;
    fn GetModuleFileNameW(m: P, name: *mut u16, n: u32) -> u32;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Shape { rank: i64, dims: *const i64 }

struct Api {
    get_tensor: unsafe extern "C" fn(P, *const c_char, *mut P) -> i32,
    get_output: unsafe extern "C" fn(P, *mut P) -> i32,
    data: unsafe extern "C" fn(P, *mut P) -> i32,
    tensor_free: unsafe extern "C" fn(P),
    start: unsafe extern "C" fn(P) -> i32,
    wait: unsafe extern "C" fn(P) -> i32,
    request: unsafe extern "C" fn(P, *mut P) -> i32,
    request_free: unsafe extern "C" fn(P),
    model: P,
}
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

fn own_path() -> Option<PathBuf> {
    unsafe {
        let mut m: P = std::ptr::null_mut(); let mut b = [0u16; 2048];
        if GetModuleHandleExW(6, own_path as *const () as *const u16, &mut m) == 0 { return None; } // by address, without holding it
        let n = GetModuleFileNameW(m, b.as_mut_ptr(), b.len() as u32) as usize; Some(PathBuf::from(std::ffi::OsString::from_wide(&b[..n])))
    }
}

fn folders() -> Vec<PathBuf> {
    let mut o = vec![];
    if let Some(t) = own_path().and_then(|p| Some(p.parent()?.parent()?.join("Resources").join("openvino.txt"))).and_then(|p| std::fs::read_to_string(p).ok()) {
        o.push(PathBuf::from(t.trim_start_matches('\u{feff}').trim()));
    }
    if let Some(l) = std::env::var_os("LOCALAPPDATA") { o.push(Path::new(&l).join(r"npu-fm-piano\venv\Lib\site-packages\openvino\libs")); }
    o
}

/// Compiled once for all instances in the program.
fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        let dir = folders().into_iter().find(|d| d.is_absolute() && d.join("openvino_c.dll").exists())?;
        unsafe { load(&dir) }.map_err(|e| eprintln!("NPU Piano: {e}")).ok()
    }).as_ref()
}

unsafe fn load(dir: &Path) -> Result<Api, String> {
    let w: Vec<u16> = dir.join("openvino_c.dll").as_os_str().encode_wide().chain([0]).collect();
    let m = LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), 0x1100); // dependencies from its own folder
    if m.is_null() { return Err("openvino_c.dll does not load".into()); }
    macro_rules! f { ($n:literal) => {{ let p = GetProcAddress(m, concat!($n, "\0").as_ptr() as *const c_char); if p.is_null() { return Err(concat!("no ", $n).into()); } std::mem::transmute(p) }} }
    let last: unsafe extern "C" fn() -> *const c_char = f!("ov_get_last_err_msg");
    let ok = |s: i32, what: &str| if s == 0 { Ok(()) } else { let e = last(); Err(format!("{what}: {s} {}", if e.is_null() { "".into() } else { CStr::from_ptr(e).to_string_lossy() })) };
    let core_create: unsafe extern "C" fn(*mut P) -> i32 = f!("ov_core_create");
    let tensor: unsafe extern "C" fn(u32, Shape, *mut c_void, *mut P) -> i32 = f!("ov_tensor_create_from_host_ptr");
    let read: unsafe extern "C" fn(P, *const c_char, usize, P, *mut P) -> i32 = f!("ov_core_read_model_from_memory_buffer");
    let compile: unsafe extern "C" fn(P, P, *const c_char, usize, *mut P, ...) -> i32 = f!("ov_core_compile_model");
    let model_free: unsafe extern "C" fn(P) = f!("ov_model_free");
    let api = Api { get_tensor: f!("ov_infer_request_get_tensor"), get_output: f!("ov_infer_request_get_output_tensor"), data: f!("ov_tensor_data"), tensor_free: f!("ov_tensor_free"),
        start: f!("ov_infer_request_start_async"), wait: f!("ov_infer_request_wait"), request: f!("ov_compiled_model_create_infer_request"), request_free: f!("ov_infer_request_free"), model: std::ptr::null_mut() };
    let (mut core, mut w, mut model, mut cm): (P, P, P, P) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
    ok(core_create(&mut core), "core")?;
    let bin: &'static [u8] = include_bytes!("../data/model.bin"); let xml = CString::new(&include_bytes!("../data/model.xml")[..]).map_err(|e| e.to_string())?;
    let dims = [bin.len() as i64]; ok(tensor(16, Shape { rank: 1, dims: dims.as_ptr() }, bin.as_ptr() as P, &mut w), "weights")?;
    ok(read(core, xml.as_ptr(), xml.as_bytes().len(), w, &mut model), "model")?;
    let r = compile(core, model, c"NPU".as_ptr(), 4, &mut cm, c"PERFORMANCE_HINT".as_ptr(), c"LATENCY".as_ptr(), c"NPU_TURBO".as_ptr(), c"YES".as_ptr());
    let r = ok(r, "NPU"); model_free(model); (api.tensor_free)(w); r?; // the core stays: the compiled model belongs to it
    Ok(Api { model: cm, ..api })
}

struct Slot { req: P, tensors: Vec<P>, input: [*mut u16; 7], output: *const f32 }

/// The NPU's requests of one plug-in instance.
pub struct Npu { api: &'static Api, slots: Vec<Slot> }

impl Npu {
    pub fn open() -> Option<Npu> {
        let api = api()?; let mut n = Npu { api, slots: vec![] };
        const LEN: [usize; 7] = [T * 4 * 2 * K, T * N * 2 * K, T * N, T * N, T, T, T];
        for _ in 0..SLOTS {
            unsafe {
                let mut s = Slot { req: std::ptr::null_mut(), tensors: vec![], input: [std::ptr::null_mut(); 7], output: std::ptr::null() };
                if (api.request)(api.model, &mut s.req) != 0 { return None; }
                let mut ok = true;
                for (i, name) in [c"P", c"Q", c"Cc", c"Cs", c"Sa", c"Sb", c"G"].iter().enumerate() {
                    let (mut t, mut d): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
                    ok &= (api.get_tensor)(s.req, name.as_ptr(), &mut t) == 0 && (api.data)(t, &mut d) == 0 && !d.is_null();
                    if !t.is_null() { s.tensors.push(t); }
                    if ok { std::ptr::write_bytes(d as *mut u16, 0, LEN[i]); s.input[i] = d as *mut u16; }
                }
                let (mut t, mut d): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
                ok &= (api.get_output)(s.req, &mut t) == 0 && (api.data)(t, &mut d) == 0 && !d.is_null();
                if !t.is_null() { s.tensors.push(t); }
                s.output = d as *const f32; n.slots.push(s);
                if !ok { return None; }
            }
        }
        for i in 0..SLOTS { n.start(i); if !n.wait(i) { return None; } } // one run now, not in the middle of the music
        Some(n)
    }
    pub fn slots(&self) -> usize { SLOTS }
    pub fn inputs(&self, i: usize) -> [*mut u16; 7] { self.slots[i].input }
    pub fn start(&self, i: usize) { unsafe { (self.api.start)(self.slots[i].req); } }
    pub fn wait(&self, i: usize) -> bool { unsafe { (self.api.wait)(self.slots[i].req) == 0 } }
    pub fn output(&self, i: usize) -> &[f32] { unsafe { std::slice::from_raw_parts(self.slots[i].output, 2 * N) } }
}
impl Drop for Npu { fn drop(&mut self) { unsafe { for s in &self.slots { (self.api.wait)(s.req); for t in &s.tensors { (self.api.tensor_free)(*t); } (self.api.request_free)(s.req); } } } }
