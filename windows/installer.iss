; Paradigm Sprite Forge - Windows installer (built by GitHub Actions with Inno Setup 6)
#define AppName "Paradigm Sprite Forge"
#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

[Setup]
AppId={{8D3B7C51-2E4A-4F0B-9C61-5A7E2B1D9F42}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Matthew Evans
DefaultDirName={localappdata}\Programs\ParadigmSpriteForge
DefaultGroupName={#AppName}
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=ParadigmSpriteForge-Setup-{#AppVersion}
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\windows\icon.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
LicenseFile=..\LICENSE

[Files]
Source: "..\forge\*"; DestDir: "{app}\forge"; Flags: recursesubdirs ignoreversion; Excludes: "__pycache__\*"
Source: "..\web\*"; DestDir: "{app}\web"; Flags: recursesubdirs ignoreversion
Source: "..\unity\*"; DestDir: "{app}\unity"; Flags: recursesubdirs ignoreversion
Source: "..\windows\*"; DestDir: "{app}\windows"; Flags: ignoreversion; Excludes: "installer.iss"
Source: "..\tools\uv.exe"; DestDir: "{app}\tools"; Flags: ignoreversion
Source: "..\requirements.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion isreadme
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: "-m forge.server"; WorkingDir: "{app}"; IconFilename: "{app}\windows\icon.ico"; Comment: "Make game sprites, animations and tilesets"
Name: "{group}\{#AppName}"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: "-m forge.server"; WorkingDir: "{app}"; IconFilename: "{app}\windows\icon.ico"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\windows\install.ps1"" -AppDir ""{app}"" -NoShortcut"; StatusMsg: "Downloading and installing the AI libraries (about 3 GB). A window shows the progress; this can take 10-20 minutes..."; Flags: waituntilterminated
Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: "-m forge.server"; WorkingDir: "{app}"; Description: "Open {#AppName} now"; Flags: postinstall nowait skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\uv-cache"
Type: filesandordirs; Name: "{app}\forge\__pycache__"
Type: files; Name: "{app}\install-log.txt"
