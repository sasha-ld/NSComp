#![cfg(windows)]

use std::ffi::OsString;
use std::os::windows::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicIsize, AtomicU32, Ordering};

use windows::core::{implement, GUID, HRESULT, IUnknown, Interface, PWSTR};
use windows::Win32::Foundation::{
    BOOL, CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, ERROR_FILE_NOT_FOUND, E_FAIL,
    E_INVALIDARG, E_NOINTERFACE, E_POINTER, HINSTANCE, S_FALSE, S_OK,
};
use windows::Win32::System::Com::{
    CoTaskMemAlloc, CoTaskMemFree, IBindCtx, IClassFactory, IClassFactory_Impl,
};
use windows::Win32::System::LibraryLoader::GetModuleFileNameW;
use windows::Win32::System::SystemServices::DLL_PROCESS_ATTACH;
use windows::Win32::UI::Shell::{
    ECF_DEFAULT, ECF_HASSUBCOMMANDS, ECS_ENABLED, ECS_HIDDEN, IEnumExplorerCommand,
    IEnumExplorerCommand_Impl, IExplorerCommand, IExplorerCommand_Impl, IShellItemArray,
    SIGDN_FILESYSPATH,
};

// Уникальный CLSID для NSComp Windows 11 Context Menu: {9E4B7C31-2F8A-4D15-B6E0-7A1C3D8F5201}
const CLSID_NSCOMP_COMMAND: GUID = GUID::from_u128(0x9e4b7c31_2f8a_4d15_b6e0_7a1c3d8f5201);

static DLL_MODULE: AtomicIsize = AtomicIsize::new(0);
static DLL_LOCKS: AtomicU32 = AtomicU32::new(0);
static DLL_OBJECTS: AtomicU32 = AtomicU32::new(0);

struct DllRef;

impl DllRef {
    fn new() -> Self {
        DLL_OBJECTS.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Clone for DllRef {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl Drop for DllRef {
    fn drop(&mut self) {
        DLL_OBJECTS.fetch_sub(1, Ordering::AcqRel);
    }
}

#[no_mangle]
pub extern "system" fn DllMain(
    hinst: HINSTANCE,
    reason: u32,
    _reserved: *mut core::ffi::c_void,
) -> BOOL {
    if reason == DLL_PROCESS_ATTACH {
        DLL_MODULE.store(hinst.0 as isize, Ordering::Relaxed);
    }
    BOOL(1)
}

#[no_mangle]
pub extern "system" fn DllCanUnloadNow() -> HRESULT {
    if DLL_LOCKS.load(Ordering::Acquire) == 0 && DLL_OBJECTS.load(Ordering::Acquire) == 0 {
        S_OK
    } else {
        S_FALSE
    }
}

#[no_mangle]
pub unsafe extern "system" fn DllGetClassObject(
    rclsid: *const GUID,
    riid: *const GUID,
    ppv: *mut *mut core::ffi::c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    *ppv = core::ptr::null_mut();
    if rclsid.is_null() || riid.is_null() {
        return E_INVALIDARG;
    }
    if *rclsid != CLSID_NSCOMP_COMMAND {
        return CLASS_E_CLASSNOTAVAILABLE;
    }
    let factory: IClassFactory = ClassFactory(DllRef::new()).into();
    factory.query(riid, ppv)
}

fn alloc_co_wstring(s: &str) -> windows::core::Result<PWSTR> {
    let mut wide: Vec<u16> = s.encode_utf16().collect();
    wide.push(0);
    let byte_len = wide.len() * 2;
    unsafe {
        let ptr = CoTaskMemAlloc(byte_len) as *mut u16;
        if ptr.is_null() {
            return Err(windows::core::Error::from(E_POINTER));
        }
        core::ptr::copy_nonoverlapping(wide.as_ptr(), ptr, wide.len());
        Ok(PWSTR(ptr))
    }
}

fn get_gui_exe_path() -> Option<PathBuf> {
    let hmod = HINSTANCE(DLL_MODULE.load(Ordering::Relaxed) as *mut core::ffi::c_void);
    let mut buf = vec![0u16; 1024];
    let len = unsafe { GetModuleFileNameW(hmod, &mut buf) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    let dll_path = PathBuf::from(OsString::from_wide(&buf[..len]));
    let dir = dll_path.parent()?;
    Some(dir.join("nscomp-gui.exe"))
}

fn get_icon_spec() -> String {
    match get_gui_exe_path() {
        Some(p) => format!("{},0", p.display()),
        None => "nscomp-gui.exe,0".to_string(),
    }
}

fn get_selected_paths(items: Option<&IShellItemArray>) -> Vec<PathBuf> {
    let Some(arr) = items else {
        return Vec::new();
    };
    let Ok(count) = (unsafe { arr.GetCount() }) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count {
        if let Ok(item) = unsafe { arr.GetItemAt(i) } {
            if let Ok(pwstr) = unsafe { item.GetDisplayName(SIGDN_FILESYSPATH) } {
                if let Ok(s) = unsafe { pwstr.to_string() } {
                    out.push(PathBuf::from(s));
                }
                unsafe {
                    CoTaskMemFree(Some(pwstr.0 as *const core::ffi::c_void));
                }
            }
        }
    }
    out
}

fn is_nsc_archive(path: &Path) -> bool {
    let lower = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    (lower.ends_with(".nsc")
        || lower.ends_with(".zip")
        || lower.ends_with(".7z")
        || lower.ends_with(".tar")
        || lower.ends_with(".tgz")
        || lower.ends_with(".gz"))
        && !path.is_dir()
}

#[derive(Clone, Copy)]
enum ActionKind {
    PackQuick,
    PackQueue,
    OpenNsc,
    ExtractHere,
    ExtractFolder,
}

impl ActionKind {
    fn title(self) -> &'static str {
        match self {
            ActionKind::PackQuick => "Сжать в одноимённый .nsc",
            ActionKind::PackQueue => "Добавить в архив...",
            ActionKind::OpenNsc => "Открыть в NSComp",
            ActionKind::ExtractHere => "Извлечь в текущую папку",
            ActionKind::ExtractFolder => "Извлечь в одноимённую папку",
        }
    }

    fn is_archive_action(self) -> bool {
        matches!(
            self,
            ActionKind::OpenNsc | ActionKind::ExtractHere | ActionKind::ExtractFolder
        )
    }

    fn guid(self) -> GUID {
        match self {
            ActionKind::PackQuick => GUID::from_u128(0x9e4b7c31_2f8a_4d15_b6e0_7a1c3d8f5211),
            ActionKind::PackQueue => GUID::from_u128(0x9e4b7c31_2f8a_4d15_b6e0_7a1c3d8f5212),
            ActionKind::OpenNsc => GUID::from_u128(0x9e4b7c31_2f8a_4d15_b6e0_7a1c3d8f5213),
            ActionKind::ExtractHere => GUID::from_u128(0x9e4b7c31_2f8a_4d15_b6e0_7a1c3d8f5214),
            ActionKind::ExtractFolder => GUID::from_u128(0x9e4b7c31_2f8a_4d15_b6e0_7a1c3d8f5215),
        }
    }
}

#[implement(IClassFactory)]
struct ClassFactory(#[allow(dead_code)] DllRef);

impl IClassFactory_Impl for ClassFactory_Impl {
    fn CreateInstance(
        &self,
        punkouter: Option<&IUnknown>,
        riid: *const GUID,
        ppvobject: *mut *mut core::ffi::c_void,
    ) -> windows::core::Result<()> {
        if punkouter.is_some() {
            return Err(windows::core::Error::from(CLASS_E_NOAGGREGATION));
        }
        if ppvobject.is_null() || riid.is_null() {
            return Err(windows::core::Error::from(E_POINTER));
        }
        let cmd: IExplorerCommand = RootCommand(DllRef::new()).into();
        let hr = unsafe { cmd.query(riid, ppvobject) };
        if hr.is_ok() {
            Ok(())
        } else {
            Err(windows::core::Error::from(hr))
        }
    }

    fn LockServer(&self, flock: BOOL) -> windows::core::Result<()> {
        if flock.as_bool() {
            DLL_LOCKS.fetch_add(1, Ordering::AcqRel);
        } else {
            DLL_LOCKS.fetch_sub(1, Ordering::AcqRel);
        }
        Ok(())
    }
}

#[implement(IExplorerCommand)]
struct RootCommand(#[allow(dead_code)] DllRef);

impl IExplorerCommand_Impl for RootCommand_Impl {
    fn GetTitle(&self, _psiitemarray: Option<&IShellItemArray>) -> windows::core::Result<PWSTR> {
        alloc_co_wstring("NSComp")
    }

    fn GetIcon(&self, _psiitemarray: Option<&IShellItemArray>) -> windows::core::Result<PWSTR> {
        alloc_co_wstring(&get_icon_spec())
    }

    fn GetToolTip(&self, _psiitemarray: Option<&IShellItemArray>) -> windows::core::Result<PWSTR> {
        alloc_co_wstring("Архиватор NSComp (.nsc)")
    }

    fn GetCanonicalName(&self) -> windows::core::Result<GUID> {
        Ok(CLSID_NSCOMP_COMMAND)
    }

    fn GetState(
        &self,
        psiitemarray: Option<&IShellItemArray>,
        _foktobeslow: BOOL,
    ) -> windows::core::Result<u32> {
        if !get_selected_paths(psiitemarray).is_empty() {
            Ok(ECS_ENABLED.0 as u32)
        } else {
            Ok(ECS_HIDDEN.0 as u32)
        }
    }

    fn Invoke(
        &self,
        _psiitemarray: Option<&IShellItemArray>,
        _pbc: Option<&IBindCtx>,
    ) -> windows::core::Result<()> {
        Ok(())
    }

    fn GetFlags(&self) -> windows::core::Result<u32> {
        Ok(ECF_HASSUBCOMMANDS.0 as u32)
    }

    fn EnumSubCommands(&self) -> windows::core::Result<IEnumExplorerCommand> {
        let cmds: Vec<IExplorerCommand> = vec![
            SubCommand(ActionKind::OpenNsc, DllRef::new()).into(),
            SubCommand(ActionKind::ExtractHere, DllRef::new()).into(),
            SubCommand(ActionKind::ExtractFolder, DllRef::new()).into(),
            SubCommand(ActionKind::PackQuick, DllRef::new()).into(),
            SubCommand(ActionKind::PackQueue, DllRef::new()).into(),
        ];
        Ok(SubCommandEnum {
            cmds,
            index: AtomicU32::new(0),
            _dll: DllRef::new(),
        }
        .into())
    }
}

#[implement(IExplorerCommand)]
struct SubCommand(ActionKind, #[allow(dead_code)] DllRef);

impl IExplorerCommand_Impl for SubCommand_Impl {
    fn GetTitle(&self, _psiitemarray: Option<&IShellItemArray>) -> windows::core::Result<PWSTR> {
        alloc_co_wstring(self.0.title())
    }

    fn GetIcon(&self, _psiitemarray: Option<&IShellItemArray>) -> windows::core::Result<PWSTR> {
        alloc_co_wstring(&get_icon_spec())
    }

    fn GetToolTip(&self, _psiitemarray: Option<&IShellItemArray>) -> windows::core::Result<PWSTR> {
        alloc_co_wstring(self.0.title())
    }

    fn GetCanonicalName(&self) -> windows::core::Result<GUID> {
        Ok(self.0.guid())
    }

    fn GetState(
        &self,
        psiitemarray: Option<&IShellItemArray>,
        _foktobeslow: BOOL,
    ) -> windows::core::Result<u32> {
        let paths = get_selected_paths(psiitemarray);
        if paths.is_empty() {
            return Ok(ECS_HIDDEN.0 as u32);
        }
        let single_nsc = paths.len() == 1 && is_nsc_archive(&paths[0]);
        let visible = if self.0.is_archive_action() {
            single_nsc
        } else {
            !single_nsc
        };
        Ok(if visible {
            ECS_ENABLED.0 as u32
        } else {
            ECS_HIDDEN.0 as u32
        })
    }

    fn Invoke(
        &self,
        psiitemarray: Option<&IShellItemArray>,
        _pbc: Option<&IBindCtx>,
    ) -> windows::core::Result<()> {
        let paths = get_selected_paths(psiitemarray);
        if paths.is_empty() {
            return Ok(());
        }
        let Some(exe) = get_gui_exe_path() else {
            return Err(windows::core::Error::from(HRESULT::from_win32(
                ERROR_FILE_NOT_FOUND.0,
            )));
        };
        let mut cmd = Command::new(exe);
        match self.0 {
            ActionKind::PackQuick => {
                cmd.arg("--pack");
                for p in &paths {
                    cmd.arg(p);
                }
            }
            ActionKind::PackQueue => {
                cmd.arg("--queue");
                for p in &paths {
                    cmd.arg(p);
                }
            }
            ActionKind::OpenNsc => {
                cmd.arg(&paths[0]);
            }
            ActionKind::ExtractHere => {
                cmd.arg("--extract-here").arg(&paths[0]);
            }
            ActionKind::ExtractFolder => {
                cmd.arg("--extract-folder").arg(&paths[0]);
            }
        }
        cmd.spawn().map_err(|e| {
            let hr = e
                .raw_os_error()
                .map(|code| HRESULT::from_win32(code as u32))
                .unwrap_or(E_FAIL);
            windows::core::Error::from(hr)
        })?;
        Ok(())
    }

    fn GetFlags(&self) -> windows::core::Result<u32> {
        Ok(ECF_DEFAULT.0 as u32)
    }

    fn EnumSubCommands(&self) -> windows::core::Result<IEnumExplorerCommand> {
        Err(windows::core::Error::from(E_NOINTERFACE))
    }
}

#[implement(IEnumExplorerCommand)]
struct SubCommandEnum {
    cmds: Vec<IExplorerCommand>,
    index: AtomicU32,
    #[allow(dead_code)]
    _dll: DllRef,
}

impl IEnumExplorerCommand_Impl for SubCommandEnum_Impl {
    fn Next(
        &self,
        celt: u32,
        puelement: *mut Option<IExplorerCommand>,
        pceltfetched: *mut u32,
    ) -> HRESULT {
        if puelement.is_null() {
            return E_POINTER;
        }
        if celt > 1 && pceltfetched.is_null() {
            return E_INVALIDARG;
        }
        let mut fetched = 0u32;
        for i in 0..celt {
            let cur = self.index.load(Ordering::Relaxed) as usize;
            if cur >= self.cmds.len() {
                break;
            }
            self.index.store((cur + 1) as u32, Ordering::Relaxed);
            unsafe {
                std::ptr::write(puelement.add(i as usize), Some(self.cmds[cur].clone()));
            }
            fetched += 1;
        }
        if !pceltfetched.is_null() {
            unsafe {
                *pceltfetched = fetched;
            }
        }
        if fetched == celt {
            S_OK
        } else {
            S_FALSE
        }
    }

    fn Skip(&self, celt: u32) -> windows::core::Result<()> {
        let cur = self.index.load(Ordering::Relaxed);
        let next = cur.saturating_add(celt).min(self.cmds.len() as u32);
        self.index.store(next, Ordering::Relaxed);
        if next - cur == celt {
            Ok(())
        } else {
            Err(windows::core::Error::from(S_FALSE))
        }
    }

    fn Reset(&self) -> windows::core::Result<()> {
        self.index.store(0, Ordering::Relaxed);
        Ok(())
    }

    fn Clone(&self) -> windows::core::Result<IEnumExplorerCommand> {
        Ok(SubCommandEnum {
            cmds: self.cmds.clone(),
            index: AtomicU32::new(self.index.load(Ordering::Relaxed)),
            _dll: DllRef::new(),
        }
        .into())
    }
}
