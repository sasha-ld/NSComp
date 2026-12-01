; Inno Setup 6 Script for NSComp (NS11 / NSCA Archiver)
#define MyAppName "NSComp"
#define MyAppVersion "0.30.0"
#define MyAppPublisher "A. Ksenofontov"
#define MyAppExeName "nscomp-gui.exe"

[Setup]
AppId={{8D7E4A21-6C5B-4B9E-A3D1-9F4E2B1C7A50}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=NSComp-Setup-{#MyAppVersion}
SetupIconFile=..\gui\src-tauri\icons\icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ChangesAssociations=yes

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "assocnsc"; Description: "Ассоциировать файлы .nsc с NSComp (открытие двойным кликом)"; GroupDescription: "Интеграция с Windows"
Name: "contextmenu"; Description: "Добавить «Сжать в NSComp (.nsc)» в контекстное меню Проводника"; GroupDescription: "Интеграция с Windows"
Name: "win11menu"; Description: "Добавить подменю NSComp в главное контекстное меню Windows 11"; GroupDescription: "Интеграция с Windows"

[Files]
Source: "..\gui\src-tauri\target\release\nscomp-gui.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\release\nscomp.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\shell-ext\target\release\nscomp_shell.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "NSCompShell.msix"; DestDir: "{app}"; Flags: ignoreversion
Source: "NSCompShell.cer"; DestDir: "{app}"; Flags: ignoreversion
Source: "msix\Assets\*.png"; DestDir: "{app}\Assets"; Flags: ignoreversion
Source: "register_win11_menu.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "unregister_win11_menu.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\docs\manual.html"; DestDir: "{app}\docs"; Flags: ignoreversion
Source: "..\docs\visualizer.html"; DestDir: "{app}\docs"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Мануал NSComp"; Filename: "{app}\docs\manual.html"
Name: "{group}\Визуализатор BWT-NS"; Filename: "{app}\docs\visualizer.html"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
; Ассоциация .nsc (работает и без прав администратора через HKA!)
Root: HKA; Subkey: "Software\Classes\.nsc"; ValueType: string; ValueName: ""; ValueData: "NSComp.Archive"; Flags: uninsdeletevalue; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive"; ValueType: string; ValueName: ""; ValueData: "Архив NSComp (.nsc)"; Flags: uninsdeletekey; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"",0"; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" ""%1"""; Tasks: assocnsc

; Подменю NSComp для архивов .nsc (извлечение в 1 клик с компактным окном прогресса!)
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu"; Flags: deletekey uninsdeletekey; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu"; ValueType: string; ValueName: "MUIVerb"; ValueData: "NSComp"; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\{#MyAppExeName}"",0"; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu"; ValueType: string; ValueName: "SubCommands"; ValueData: ""; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu\shell\01_open"; ValueType: string; ValueName: ""; ValueData: "Открыть в NSComp"; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu\shell\01_open"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\{#MyAppExeName}"",0"; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu\shell\01_open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" ""%1"""; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu\shell\02_extract_here"; ValueType: string; ValueName: ""; ValueData: "Извлечь в текущую папку"; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu\shell\02_extract_here"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\{#MyAppExeName}"",0"; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu\shell\02_extract_here\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" --extract-here ""%1"""; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu\shell\03_extract_folder"; ValueType: string; ValueName: ""; ValueData: "Извлечь в одноимённую папку"; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu\shell\03_extract_folder"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\{#MyAppExeName}"",0"; Tasks: assocnsc
Root: HKA; Subkey: "Software\Classes\NSComp.Archive\shell\NSCompMenu\shell\03_extract_folder\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" --extract-folder ""%1"""; Tasks: assocnsc

; Каскадное подменю Проводника NSComp для любых файлов и папок (deletekey убирает старый command!):
Root: HKA; Subkey: "Software\Classes\*\shell\NSCompPack"; Flags: deletekey uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\*\shell\NSCompPack"; ValueType: string; ValueName: "MUIVerb"; ValueData: "NSComp"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\*\shell\NSCompPack"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\{#MyAppExeName}"",0"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\*\shell\NSCompPack"; ValueType: string; ValueName: "SubCommands"; ValueData: ""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\*\shell\NSCompPack\shell\01_quick"; ValueType: string; ValueName: ""; ValueData: "Сжать в одноимённый .nsc"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\*\shell\NSCompPack\shell\01_quick"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\{#MyAppExeName}"",0"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\*\shell\NSCompPack\shell\01_quick\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" --pack ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\*\shell\NSCompPack\shell\02_add"; ValueType: string; ValueName: ""; ValueData: "Добавить в архив..."; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\*\shell\NSCompPack\shell\02_add"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\{#MyAppExeName}"",0"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\*\shell\NSCompPack\shell\02_add\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" --queue ""%1"""; Tasks: contextmenu

Root: HKA; Subkey: "Software\Classes\Directory\shell\NSCompPack"; Flags: deletekey uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\NSCompPack"; ValueType: string; ValueName: "MUIVerb"; ValueData: "NSComp"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\NSCompPack"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\{#MyAppExeName}"",0"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\NSCompPack"; ValueType: string; ValueName: "SubCommands"; ValueData: ""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\NSCompPack\shell\01_quick"; ValueType: string; ValueName: ""; ValueData: "Сжать папку в одноимённый .nsc"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\NSCompPack\shell\01_quick"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\{#MyAppExeName}"",0"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\NSCompPack\shell\01_quick\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" --pack ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\NSCompPack\shell\02_add"; ValueType: string; ValueName: ""; ValueData: "Добавить в архив..."; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\NSCompPack\shell\02_add"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\{#MyAppExeName}"",0"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\NSCompPack\shell\02_add\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" --queue ""%1"""; Tasks: contextmenu

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\register_win11_menu.ps1"" -AppDir ""{app}"""; StatusMsg: "Регистрация контекстного меню Windows 11..."; Flags: runhidden waituntilterminated; Tasks: win11menu
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\unregister_win11_menu.ps1"""; Flags: runhidden waituntilterminated; RunOnceId: "UnregNSCompWin11Menu"
