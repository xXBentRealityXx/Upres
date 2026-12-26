; Installs for the current user only, so Windows does not ask for an administrator.
; Built by build.py, which defines VERSION, FILES (the program) and OUTPUT.
Unicode true
!include MUI2.nsh
!include x64.nsh
!include WinVer.nsh
!include FileFunc.nsh

Name "Upres"
OutFile "${OUTPUT}"
InstallDir "$LOCALAPPDATA\Programs\Upres"
RequestExecutionLevel user
SetCompressor /SOLID /FINAL lzma
BrandingText "Upres ${VERSION}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey ProductName "Upres"
VIAddVersionKey FileDescription "Upres installer"
VIAddVersionKey FileVersion "${VERSION}"
VIAddVersionKey ProductVersion "${VERSION}"
VIAddVersionKey LegalCopyright ""

!define UNINSTALL "Software\Microsoft\Windows\CurrentVersion\Uninstall\Upres"
!define OPENWITH "Software\Classes\Applications\Upres.exe"
!define MUI_ICON "${FILES}\..\upres.ico"
!define MUI_UNICON "${FILES}\..\upres.ico"
!define MUI_WELCOMEFINISHPAGE_BITMAP "${NSISDIR}\Contrib\Graphics\Wizard\nsis3-grey.bmp"
!define MUI_WELCOMEPAGE_TITLE "Upres ${VERSION}"
!define MUI_WELCOMEPAGE_TEXT "This installs Upres for your Windows account.$\r$\n$\r$\nThe first time you start it, Upres downloads the parts that suit your graphics card. For an NVIDIA card that is about ${DOWNLOAD}.$\r$\n$\r$\nIf Upres is already installed, this updates it. Your settings and downloaded AI models stay."
!define MUI_FINISHPAGE_RUN "$INSTDIR\Upres.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Start Upres"
!define MUI_FINISHPAGE_SHOWREADME
!define MUI_FINISHPAGE_SHOWREADME_TEXT "Put a shortcut on the desktop"
!define MUI_FINISHPAGE_SHOWREADME_FUNCTION desktopShortcut
!define MUI_PAGE_CUSTOMFUNCTION_PRE skipWhenUpdating
!insertmacro MUI_PAGE_WELCOME
!define MUI_PAGE_CUSTOMFUNCTION_SHOW closeWhenUpdated
!insertmacro MUI_PAGE_INSTFILES
!define MUI_PAGE_CUSTOMFUNCTION_PRE skipWhenUpdating
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Var updating   ; 1 when Upres started this itself. Then there is nothing to ask, and Upres starts again afterwards.

Function skipWhenUpdating
  ${If} $updating == 1
    Abort
  ${EndIf}
FunctionEnd

Function closeWhenUpdated
  ${If} $updating == 1
    SetAutoClose true
  ${EndIf}
FunctionEnd

Function .onInstSuccess
  ${If} $updating == 1
    Exec '"$INSTDIR\Upres.exe"'
  ${EndIf}
FunctionEnd

; Upres may need a moment to save what an export has done.
Function waitForUpres
  StrCpy $1 0
  ${While} $1 < 60
    System::Call 'kernel32::OpenMutexW(i 0x100000, i 0, w "Local\UpresRunning") p .r0'
    ${If} $0 P= 0
      Sleep 500   ; for its helpers to be gone too
      ${Break}
    ${EndIf}
    System::Call 'kernel32::CloseHandle(p r0)'
    Sleep 500
    IntOp $1 $1 + 1
  ${EndWhile}
FunctionEnd

; Files in use cannot be replaced, so wait until Upres is closed.
!macro waitUntilClosed
  again:
  System::Call 'kernel32::OpenMutexW(i 0x100000, i 0, w "Local\UpresRunning") p .r0'
  ${If} $0 P<> 0
    System::Call 'kernel32::CloseHandle(p r0)'
    MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "Upres is open. Close it, then choose Retry." /SD IDCANCEL IDRETRY again
    Abort "Upres is open."
  ${EndIf}
!macroend

Function .onInit
  ${IfNot} ${RunningX64}
  ${OrIfNot} ${AtLeastWin10}
    MessageBox MB_ICONSTOP "Upres needs 64-bit Windows 10 or 11."
    Abort
  ${EndIf}
  ; Always the same folder: the uninstaller deletes it, so it must never be one with other files in it.
  StrCpy $INSTDIR "$LOCALAPPDATA\Programs\Upres"
  StrCpy $updating 0
  ${GetParameters} $R0
  ClearErrors
  ${GetOptions} $R0 "/UPDATE" $R1
  ${IfNot} ${Errors}
    StrCpy $updating 1
  ${EndIf}
FunctionEnd

Function desktopShortcut
  CreateShortcut "$DESKTOP\Upres.lnk" "$INSTDIR\Upres.exe"
FunctionEnd

Section
  ${If} $updating == 1
    DetailPrint "Waiting for Upres to close"
    Call waitForUpres
  ${EndIf}
  !insertmacro waitUntilClosed
  RMDir /r "$INSTDIR\python"
  SetOutPath "$INSTDIR"
  File /r "${FILES}\*"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateShortcut "$SMPROGRAMS\Upres.lnk" "$INSTDIR\Upres.exe"

  WriteRegStr HKCU "${UNINSTALL}" DisplayName "Upres"
  WriteRegStr HKCU "${UNINSTALL}" DisplayVersion "${VERSION}"
  WriteRegStr HKCU "${UNINSTALL}" DisplayIcon "$INSTDIR\Upres.exe"
  WriteRegStr HKCU "${UNINSTALL}" InstallLocation "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL}" UninstallString '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKCU "${UNINSTALL}" QuietUninstallString '"$INSTDIR\Uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINSTALL}" NoModify 1
  WriteRegDWORD HKCU "${UNINSTALL}" NoRepair 1
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  WriteRegDWORD HKCU "${UNINSTALL}" EstimatedSize $0

  ; Offers Upres under "Open with" for videos, without taking them over.
  WriteRegStr HKCU "${OPENWITH}" FriendlyAppName "Upres"
  WriteRegStr HKCU "${OPENWITH}\shell\open\command" "" '"$INSTDIR\Upres.exe" "%1"'
  !include "${FILES}\..\types.nsh"
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
SectionEnd

Section Uninstall
  !insertmacro waitUntilClosed
  RMDir /r "$INSTDIR\python"
  Delete "$INSTDIR\Upres.exe"
  Delete "$INSTDIR\WebView2Loader.dll"
  Delete "$INSTDIR\WebView2-license.txt"
  Delete "$INSTDIR\upres-cli.cmd"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  Delete "$SMPROGRAMS\Upres.lnk"
  Delete "$DESKTOP\Upres.lnk"
  RMDir /r "$LOCALAPPDATA\Upres\components"
  RMDir /r "$LOCALAPPDATA\Upres\WebView2"
  RMDir /r "$LOCALAPPDATA\Upres\update"
  Delete "$LOCALAPPDATA\Upres\updates.json"
  Delete "$LOCALAPPDATA\Upres\upres.log"
  ${If} ${FileExists} "$LOCALAPPDATA\Upres\weights\*"
    MessageBox MB_YESNO|MB_ICONQUESTION "Also delete the AI models that Upres downloaded?" /SD IDNO IDNO keep
    RMDir /r "$LOCALAPPDATA\Upres\weights"
    keep:
  ${EndIf}
  RMDir "$LOCALAPPDATA\Upres"
  DeleteRegKey HKCU "${UNINSTALL}"
  DeleteRegKey HKCU "${OPENWITH}"
  DeleteRegKey HKCU "Software\Upres"
SectionEnd
