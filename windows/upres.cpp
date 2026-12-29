// Upres.exe: the window of the Windows program.
//
// Shows the interface with WebView2, the browser engine that is part of Windows, and runs the
// Python side (upres/desktop.py) as a hidden child process. See that file for what the two say
// to each other. Built by windows/build.py.

#include <windows.h>
#include <dwmapi.h>
#include <powrprof.h>
#include <shellapi.h>
#include <shlobj.h>

#include <algorithm>
#include <functional>
#include <string>
#include <thread>

#include "WebView2.h"

using std::string;
using std::wstring;

static const wchar_t kClass[] = L"UpresWindow";
static const wchar_t kKey[] = L"Software\\Upres";
static const COLORREF kBackground = RGB(0x16, 0x16, 0x16);

enum : UINT {
    kLine = WM_APP,   // a line from the Python side; lParam is a wstring* to delete
    kStopped,         // the Python side ended; wParam says which start it was
    kRequest,         // a message from the page; lParam is a wstring* to delete
};

static HWND window;
static ICoreWebView2Controller* controller;
static ICoreWebView2* view;
static wstring folder;        // where Upres is installed
static wstring dataFolder;    // %LOCALAPPDATA%\Upres
static wstring appUrl;        // address of the interface, once it runs
static wstring startState = L"{}";  // what the starting page shows
static wstring filesToOpen;   // given on the command line or by a second copy, one per line
static bool pageReady, busy;
static HANDLE childInput, childProcess, childJob;
static WPARAM childNumber;

// --- Helpers -----------------------------------------------------------------

static wstring wide(const string& text) {
    int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), (int)text.size(), nullptr, 0);
    wstring out(size, 0);
    MultiByteToWideChar(CP_UTF8, 0, text.data(), (int)text.size(), out.data(), size);
    return out;
}

static wstring quoted(const wstring& text) {  // as a JSON string
    wstring out = L"\"";
    for (wchar_t c : text) {
        if (c == L'"' || c == L'\\') (out += L'\\') += c;
        else if (c < 32) { wchar_t code[8]; swprintf(code, 8, L"\\u%04x", c); out += code; }
        else out += c;
    }
    return out + L'"';
}

static bool startsWith(const wstring& text, const wstring& start) { return text.compare(0, start.size(), start) == 0; }

static void complain(const wstring& text) { MessageBoxW(window, text.c_str(), L"Upres", MB_OK | MB_ICONERROR); }

static wstring code(HRESULT result) {
    wchar_t text[16];
    swprintf(text, 16, L"0x%08lX", (unsigned long)result);
    return text;
}

// A COM callback that calls a function. A and B are what WebView2 passes to Invoke.
template <class Interface, const IID* id, class A, class B>
struct Callback final : Interface {
    LONG count = 1;
    std::function<void(A, B)> action;
    explicit Callback(std::function<void(A, B)> f) : action(std::move(f)) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID wanted, void** out) override {
        if (wanted != IID_IUnknown && wanted != *id) { *out = nullptr; return E_NOINTERFACE; }
        *out = this;
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return InterlockedIncrement(&count); }
    ULONG STDMETHODCALLTYPE Release() override {
        LONG left = InterlockedDecrement(&count);
        if (!left) delete this;
        return left;
    }
    HRESULT STDMETHODCALLTYPE Invoke(A a, B b) override { action(a, b); return S_OK; }
};
#define CALLBACK_FOR(name, A, B) Callback<name, &IID_##name, A, B>

// Takes a string WebView2 allocated.
static wstring take(LPWSTR text) {
    wstring out = text ? text : L"";
    CoTaskMemFree(text);
    return out;
}

// --- The Python side ---------------------------------------------------------

static void readLines(HANDLE output, WPARAM number) {
    string text;
    char buffer[4096];
    DWORD count;
    while (ReadFile(output, buffer, sizeof buffer, &count, nullptr) && count) {
        text.append(buffer, count);
        for (size_t end; (end = text.find('\n')) != string::npos; text.erase(0, end + 1)) {
            string line = text.substr(0, end);
            while (!line.empty() && line.back() == '\r') line.pop_back();
            PostMessageW(window, kLine, number, (LPARAM) new wstring(wide(line)));
        }
    }
    CloseHandle(output);
    PostMessageW(window, kStopped, number, 0);
}

static bool startPython() {
    if (!childJob) {  // makes Windows end Python and FFmpeg when this program ends, however it ends
        childJob = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(childJob, JobObjectExtendedLimitInformation, &limits, sizeof limits);
    }
    SECURITY_ATTRIBUTES inherit = {sizeof inherit, nullptr, TRUE};
    HANDLE inputRead, inputWrite, outputRead, outputWrite;
    if (!CreatePipe(&inputRead, &inputWrite, &inherit, 0) || !CreatePipe(&outputRead, &outputWrite, &inherit, 0)) return false;
    SetHandleInformation(inputWrite, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(outputRead, HANDLE_FLAG_INHERIT, 0);
    HANDLE log = CreateFileW((dataFolder + L"\\upres.log").c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             &inherit, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOW startup = {};
    startup.cb = sizeof startup;
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = inputRead;
    startup.hStdOutput = outputWrite;
    startup.hStdError = log;
    wstring python = folder + L"\\python\\python.exe";
    // -I keeps other Python installations and settings on the computer out of it.
    wstring command = L"\"" + python + L"\" -I -X utf8 -u -m upres.desktop";
    PROCESS_INFORMATION process = {};
    bool started = CreateProcessW(python.c_str(), command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED,
                                  nullptr, folder.c_str(), &startup, &process);
    CloseHandle(inputRead);
    CloseHandle(outputWrite);
    if (log != INVALID_HANDLE_VALUE) CloseHandle(log);
    if (!started) {
        CloseHandle(inputWrite);
        CloseHandle(outputRead);
        return false;
    }
    AssignProcessToJobObject(childJob, process.hProcess);
    ResumeThread(process.hThread);
    CloseHandle(process.hThread);
    childProcess = process.hProcess;
    childInput = inputWrite;
    std::thread(readLines, outputRead, ++childNumber).detach();
    return true;
}

static void closePython(DWORD wait) {
    if (childInput) CloseHandle(childInput);  // tells it to stop
    if (childProcess) {
        WaitForSingleObject(childProcess, wait);
        CloseHandle(childProcess);
    }
    childInput = childProcess = nullptr;
}

// --- The page ----------------------------------------------------------------

static void tellPage(const wstring& json) {
    if (view) view->PostWebMessageAsJson(json.c_str());
}

static void showStart(const wstring& state) {
    startState = state;
    if (appUrl.empty()) tellPage(state);
}

static void showStartPage() {
    appUrl.clear();
    pageReady = busy = false;
    SetThreadExecutionState(ES_CONTINUOUS);
    if (!view) return;
    string html;
    HANDLE file = CreateFileW((folder + L"\\python\\Lib\\site-packages\\upres\\static\\starting.html").c_str(), GENERIC_READ,
                              FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    char buffer[4096];
    DWORD count;
    while (file != INVALID_HANDLE_VALUE && ReadFile(file, buffer, sizeof buffer, &count, nullptr) && count) html.append(buffer, count);
    if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    view->NavigateToString(wide(html).c_str());  // sends startState once it is shown
}

// Videos and folders, one per line.
static void openFiles(const wstring& paths) {
    if (!pageReady) {
        filesToOpen = paths;
        return;
    }
    wstring list;
    for (size_t from = 0, end; from < paths.size(); from = end + 1) {
        end = std::min(paths.find(L'\n', from), paths.size());
        if (end > from) list += (list.empty() ? L"" : L",") + quoted(paths.substr(from, end - from));
    }
    if (!list.empty()) tellPage(L"{\"open\":[" + list + L"]}");
}

static wstring pathOf(IShellItem* item) {
    LPWSTR text = nullptr;
    return SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &text)) ? take(text) : L"";
}

// Windows' own dialog for videos, one per line, for a folder, or for one file of another ``kind``. Empty when cancelled.
static wstring choose(bool folders, const wchar_t* title, const wstring& start, const COMDLG_FILTERSPEC* kind = nullptr) {
    IFileOpenDialog* dialog;
    if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&dialog)))) return L"";
    DWORD options;
    dialog->GetOptions(&options);
    dialog->SetOptions(options | FOS_FORCEFILESYSTEM | (folders ? FOS_PICKFOLDERS : FOS_FILEMUSTEXIST | (kind ? 0 : FOS_ALLOWMULTISELECT)));
    dialog->SetTitle(title);
    if (kind) {
        dialog->SetFileTypes(1, kind);
    } else if (!folders) {
        const COMDLG_FILTERSPEC types[] = {{L"Videos", VIDEO_PATTERNS}, {L"All files", L"*.*"}};
        dialog->SetFileTypes(2, types);
    }
    IShellItem* item;
    if (!start.empty() && SUCCEEDED(SHCreateItemFromParsingName(start.c_str(), nullptr, IID_PPV_ARGS(&item)))) {
        dialog->SetFolder(item);
        item->Release();
    }
    wstring paths;
    IShellItemArray* items;
    if (SUCCEEDED(dialog->Show(window)) && SUCCEEDED(dialog->GetResults(&items))) {
        DWORD count = 0;
        items->GetCount(&count);
        for (DWORD i = 0; i < count; i++) {
            if (FAILED(items->GetItemAt(i, &item))) continue;
            paths += (paths.empty() ? L"" : L"\n") + pathOf(item);
            item->Release();
        }
        items->Release();
    }
    dialog->Release();
    return paths;
}

static void sleepComputer() {
    HANDLE token;
    if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES, &token)) {
        TOKEN_PRIVILEGES wanted = {1, {{{}, SE_PRIVILEGE_ENABLED}}};
        if (LookupPrivilegeValueW(nullptr, SE_SHUTDOWN_NAME, &wanted.Privileges[0].Luid))
            AdjustTokenPrivileges(token, FALSE, &wanted, 0, nullptr, nullptr);
        CloseHandle(token);
    }
    SetThreadExecutionState(ES_CONTINUOUS);
    // Computers with "modern standby" refuse this, but go to sleep when their screen is turned off.
    if (!SetSuspendState(FALSE, FALSE, FALSE)) PostMessageW(window, WM_SYSCOMMAND, SC_MONITORPOWER, 2);
}

static void onRequest(const wstring& text) {
    size_t space = text.find(L' ');
    wstring kind = text.substr(0, space), value = space == wstring::npos ? L"" : text.substr(space + 1);
    if (kind == L"video") {
        openFiles(choose(false, L"Open videos", value));
    } else if (kind == L"videos") {
        openFiles(choose(true, L"Open a folder of videos", value));
    } else if (kind == L"folder") {
        wstring path = choose(true, L"Choose where to save", value);
        if (!path.empty()) tellPage(L"{\"folder\":" + quoted(path) + L"}");
    } else if (kind == L"update") {
        const COMDLG_FILTERSPEC installer = {L"Upres installer", L"Upres-Setup*.zip;Upres-Setup*.exe"};
        wstring path = choose(false, L"Choose an update", L"", &installer);
        if (!path.empty()) tellPage(L"{\"update\":" + quoted(path) + L"}");
    } else if (kind == L"sound" || kind == L"droppedsound") {
        const COMDLG_FILTERSPEC sounds = {L"Sound and videos", SOUND_PATTERNS};
        wstring path = kind == L"sound" ? choose(false, L"Choose a better recording of the same sound", value, &sounds) : value.substr(0, value.find(L'\n'));
        if (!path.empty()) tellPage(L"{\"sound\":" + quoted(path) + L"}");
    } else if (kind == L"dropped") {
        openFiles(value);
    } else if (kind == L"busy") {
        busy = value == L"1";
        SetThreadExecutionState(busy ? ES_CONTINUOUS | ES_SYSTEM_REQUIRED : ES_CONTINUOUS);
    } else if (kind == L"sleep") {
        sleepComputer();
    } else if (kind == L"ready") {
        pageReady = true;
        openFiles(filesToOpen);
        filesToOpen.clear();
    } else if (kind == L"retry") {
        DWORD written;
        if (childProcess && WaitForSingleObject(childProcess, 0) == WAIT_TIMEOUT) WriteFile(childInput, "retry\n", 6, &written, nullptr);
        else if (closePython(0), !startPython()) showStart(L"{\"error\":\"Upres could not start. Install it again.\"}");
    }
}

static wstring droppedFiles(ICoreWebView2WebMessageReceivedEventArgs* args) {
    ICoreWebView2WebMessageReceivedEventArgs2* more;
    ICoreWebView2ObjectCollectionView* objects;
    IUnknown* object;
    ICoreWebView2File* file;
    wstring paths;
    UINT32 count = 0;
    if (FAILED(args->QueryInterface(IID_ICoreWebView2WebMessageReceivedEventArgs2, (void**)&more))) return paths;
    if (SUCCEEDED(more->get_AdditionalObjects(&objects)) && objects) {
        objects->get_Count(&count);
        for (UINT32 i = 0; i < count; i++) {
            if (FAILED(objects->GetValueAtIndex(i, &object)) || !object) continue;
            if (SUCCEEDED(object->QueryInterface(IID_ICoreWebView2File, (void**)&file))) {
                LPWSTR text = nullptr;
                file->get_Path(&text);
                paths += (paths.empty() ? L"" : L"\n") + take(text);
                file->Release();
            }
            object->Release();
        }
        objects->Release();
    }
    more->Release();
    return paths;
}

static void onMessage(ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs* args) {
    LPWSTR raw = nullptr;
    if (FAILED(args->TryGetWebMessageAsString(&raw))) return;
    wstring text = take(raw);
    if (text == L"drop" || text == L"dropsound") {
        wstring files = droppedFiles(args);
        if (files.empty()) return;
        text = (text == L"drop" ? L"dropped " : L"droppedsound ") + files;
    }
    // Dialogs must not run inside a WebView2 callback, so handle it from the message loop.
    PostMessageW(window, kRequest, 0, (LPARAM) new wstring(text));
}

static void onNavigating(ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs* args) {
    LPWSTR raw = nullptr;
    args->get_Uri(&raw);
    wstring url = take(raw);
    bool own = startsWith(url, L"about:") || startsWith(url, L"data:") || (!appUrl.empty() && startsWith(url, appUrl));
    if (!own) args->put_Cancel(TRUE);
}

static void resize() {
    if (!controller) return;
    RECT area;
    GetClientRect(window, &area);
    controller->put_Bounds(area);
}

static void onView(HRESULT result, ICoreWebView2Controller* created) {
    if (FAILED(result) || !created) {
        complain(L"The window could not be created (" + code(result) + L"). Restart Windows and try again.");
        DestroyWindow(window);
        return;
    }
    controller = created;
    controller->AddRef();
    controller->get_CoreWebView2(&view);

    ICoreWebView2Controller2* colored;
    if (SUCCEEDED(controller->QueryInterface(IID_ICoreWebView2Controller2, (void**)&colored))) {
        colored->put_DefaultBackgroundColor({255, 0x16, 0x16, 0x16});  // no white flash
        colored->Release();
    }
    ICoreWebView2Settings* settings;
    if (SUCCEEDED(view->get_Settings(&settings))) {
        settings->put_AreDevToolsEnabled(FALSE);
        settings->put_AreDefaultContextMenusEnabled(FALSE);
        settings->put_IsStatusBarEnabled(FALSE);
        settings->put_IsZoomControlEnabled(FALSE);
        ICoreWebView2Settings3* keys;
        if (SUCCEEDED(settings->QueryInterface(IID_ICoreWebView2Settings3, (void**)&keys))) {
            keys->put_AreBrowserAcceleratorKeysEnabled(FALSE);  // reload, print, find
            keys->Release();
        }
        settings->Release();
    }
    EventRegistrationToken token;
    auto* message = new CALLBACK_FOR(ICoreWebView2WebMessageReceivedEventHandler, ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs*)(onMessage);
    view->add_WebMessageReceived(message, &token);
    message->Release();
    auto* navigating = new CALLBACK_FOR(ICoreWebView2NavigationStartingEventHandler, ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs*)(onNavigating);
    view->add_NavigationStarting(navigating, &token);
    navigating->Release();
    auto* shown = new CALLBACK_FOR(ICoreWebView2NavigationCompletedEventHandler, ICoreWebView2*, ICoreWebView2NavigationCompletedEventArgs*)(
        [](ICoreWebView2*, ICoreWebView2NavigationCompletedEventArgs*) { if (appUrl.empty()) tellPage(startState); });
    view->add_NavigationCompleted(shown, &token);
    shown->Release();
    auto* popup = new CALLBACK_FOR(ICoreWebView2NewWindowRequestedEventHandler, ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs*)(
        [](ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs* args) { args->put_Handled(TRUE); });
    view->add_NewWindowRequested(popup, &token);
    popup->Release();

    resize();
    controller->put_IsVisible(TRUE);
    if (appUrl.empty()) showStartPage();
    else view->Navigate(appUrl.c_str());
    controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
}

static void onEngine(HRESULT result, ICoreWebView2Environment* engine) {
    if (FAILED(result) || !engine) return onView(FAILED(result) ? result : E_FAIL, nullptr);
    auto* done = new CALLBACK_FOR(ICoreWebView2CreateCoreWebView2ControllerCompletedHandler, HRESULT, ICoreWebView2Controller*)(onView);
    result = engine->CreateCoreWebView2Controller(window, done);
    done->Release();
    if (FAILED(result)) onView(result, nullptr);
}

static bool startView() {
    auto* done = new CALLBACK_FOR(ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler, HRESULT, ICoreWebView2Environment*)(onEngine);
    HRESULT result = CreateCoreWebView2EnvironmentWithOptions(nullptr, (dataFolder + L"\\WebView2").c_str(), nullptr, done);
    done->Release();
    if (SUCCEEDED(result)) return true;
    if (result == HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)) {
        if (MessageBoxW(window, L"Upres needs Microsoft Edge WebView2, which is missing on this computer.\n\n"
                        L"Open Microsoft's download page? Install it, then start Upres again.",
                        L"Upres", MB_OKCANCEL | MB_ICONINFORMATION) == IDOK)
            ShellExecuteW(window, L"open", L"https://go.microsoft.com/fwlink/p/?LinkId=2124703", nullptr, nullptr, SW_SHOWNORMAL);
    } else {
        complain(L"The window could not be created (" + code(result) + L"). Restart Windows and try again.");
    }
    return false;
}

// --- Lines from the Python side ----------------------------------------------

static void rememberPlace();

static void showInFolder(const wstring& path) {
    PIDLIST_ABSOLUTE item = nullptr;
    if (SUCCEEDED(SHParseDisplayName(path.c_str(), nullptr, &item, 0, nullptr))) {
        SHOpenFolderAndSelectItems(item, 0, nullptr, 0);
        CoTaskMemFree(item);
    }
}

// The installer waits until this program has ended, and starts the new one.
static void installUpdate(const wstring& installer) {
    wstring command = L"\"" + installer + L"\" /UPDATE";
    STARTUPINFOW startup = {};
    startup.cb = sizeof startup;
    PROCESS_INFORMATION process = {};
    if (!CreateProcessW(installer.c_str(), command.data(), nullptr, nullptr, FALSE, 0, nullptr, dataFolder.c_str(), &startup, &process))
        return complain(L"The update could not be started (" + code(HRESULT_FROM_WIN32(GetLastError())) + L"). Close Upres and open this file:\n\n" + installer);
    AllowSetForegroundWindow(process.dwProcessId);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    rememberPlace();
    ShowWindow(window, SW_HIDE);
    DestroyWindow(window);
}

static void onLine(const wstring& line) {
    size_t space = line.find(L' ');
    if (space == wstring::npos) return;
    wstring kind = line.substr(0, space), value = line.substr(space + 1);
    if (kind == L"page") {
        showStart(value);
    } else if (kind == L"url") {
        appUrl = value;
        if (view) view->Navigate(appUrl.c_str());
    } else if (kind == L"play") {
        if ((INT_PTR)ShellExecuteW(window, L"open", value.c_str(), nullptr, nullptr, SW_SHOWNORMAL) <= 32) showInFolder(value);
    } else if (kind == L"install") {
        installUpdate(value);
    } else if (kind == L"show") {
        showInFolder(value);
    }
}

// --- The window --------------------------------------------------------------

static void rememberPlace() {
    WINDOWPLACEMENT place = {};
    place.length = sizeof place;
    if (GetWindowPlacement(window, &place)) RegSetKeyValueW(HKEY_CURRENT_USER, kKey, L"Window", REG_BINARY, &place, sizeof place);
}

static void restorePlace(int show) {
    WINDOWPLACEMENT place = {};
    DWORD size = sizeof place;
    if (RegGetValueW(HKEY_CURRENT_USER, kKey, L"Window", RRF_RT_REG_BINARY, nullptr, &place, &size) == ERROR_SUCCESS
        && size == sizeof place && place.length == sizeof place
        && MonitorFromRect(&place.rcNormalPosition, MONITOR_DEFAULTTONULL)) {
        if (place.showCmd != SW_SHOWMAXIMIZED) place.showCmd = show;
        SetWindowPlacement(window, &place);
        return;
    }
    double scale = GetDpiForWindow(window) / 96.0;
    MONITORINFO monitor = {};
    monitor.cbSize = sizeof monitor;
    GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTOPRIMARY), &monitor);
    RECT area = monitor.rcWork;
    int width = std::min((int)(1440 * scale), (int)((area.right - area.left) * 0.92));
    int height = std::min((int)(900 * scale), (int)((area.bottom - area.top) * 0.92));
    SetWindowPos(window, nullptr, (area.left + area.right - width) / 2, (area.top + area.bottom - height) / 2, width, height, SWP_NOZORDER);
    ShowWindow(window, show);
}

static LRESULT CALLBACK onEvent(HWND handle, UINT event, WPARAM w, LPARAM l) {
    switch (event) {
        case kLine: {
            wstring* line = (wstring*)l;
            if (w == childNumber) onLine(*line);
            delete line;
            return 0;
        }
        case kStopped:
            if (w == childNumber && childProcess) {
                startState = L"{\"error\":" + quoted(L"Upres stopped working. Details are in " + dataFolder + L"\\upres.log.") + L"}";
                if (appUrl.empty()) tellPage(startState);
                else showStartPage();
            }
            return 0;
        case kRequest: {
            wstring* text = (wstring*)l;
            onRequest(*text);
            delete text;
            return 0;
        }
        case WM_COPYDATA: {  // a second copy was started
            COPYDATASTRUCT* data = (COPYDATASTRUCT*)l;
            if (IsIconic(handle)) ShowWindow(handle, SW_RESTORE);
            SetForegroundWindow(handle);
            if (data->cbData >= sizeof(wchar_t)) openFiles(wstring((wchar_t*)data->lpData, data->cbData / sizeof(wchar_t)));
            return TRUE;
        }
        case WM_SIZE:
            if (controller) controller->put_IsVisible(w != SIZE_MINIMIZED);
            resize();
            return 0;
        case WM_MOVE:
            if (controller) controller->NotifyParentWindowPositionChanged();
            return 0;
        case WM_DPICHANGED: {
            RECT* area = (RECT*)l;
            SetWindowPos(handle, nullptr, area->left, area->top, area->right - area->left, area->bottom - area->top, SWP_NOZORDER | SWP_NOACTIVATE);
            return 0;
        }
        case WM_GETMINMAXINFO:
            ((MINMAXINFO*)l)->ptMinTrackSize = {(LONG)(900 * GetDpiForWindow(handle) / 96), (LONG)(560 * GetDpiForWindow(handle) / 96)};
            return 0;
        case WM_SETFOCUS:
            if (controller) controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
            return 0;
        case WM_CLOSE:
            if (busy && MessageBoxW(handle, L"A video is still being exported. If you close Upres now, it stops, and can carry on the next time you open Upres.", L"Upres",
                                    MB_OKCANCEL | MB_ICONWARNING | MB_DEFBUTTON2) != IDOK) return 0;
            rememberPlace();
            ShowWindow(handle, SW_HIDE);
            DestroyWindow(handle);
            return 0;
        case WM_DESTROY:
            if (controller) controller->Close();
            closePython(busy ? 12000 : 1500);  // it may be saving the part of an export that is done
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(handle, event, w, l);
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    int count = 0;
    LPWSTR* arguments = CommandLineToArgvW(GetCommandLineW(), &count);
    for (int i = 1; i < count; i++) {
        static wchar_t full[32768];
        DWORD size = GetFullPathNameW(arguments[i], 32768, full, nullptr);
        filesToOpen += (filesToOpen.empty() ? L"" : L"\n") + wstring(size && size < 32768 ? full : arguments[i]);
    }
    LocalFree(arguments);

    CreateMutexW(nullptr, FALSE, L"Local\\UpresRunning");  // the installer looks for this too
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        for (int i = 0; i < 50; i++, Sleep(100)) {  // it may still be opening
            HWND other = FindWindowW(kClass, nullptr);
            if (!other) continue;
            DWORD process;
            GetWindowThreadProcessId(other, &process);
            AllowSetForegroundWindow(process);
            COPYDATASTRUCT data = {0, (DWORD)(filesToOpen.size() * sizeof(wchar_t)), filesToOpen.data()};
            SendMessageW(other, WM_COPYDATA, 0, (LPARAM)&data);
            return 0;
        }
        return 0;
    }

    wchar_t path[32768];
    GetModuleFileNameW(nullptr, path, 32768);
    folder = path;
    folder.erase(folder.find_last_of(L'\\'));
    LPWSTR local = nullptr;
    SHGetKnownFolderPath(FOLDERID_LocalAppData, KF_FLAG_CREATE, nullptr, &local);
    dataFolder = take(local) + L"\\Upres";
    CreateDirectoryW(dataFolder.c_str(), nullptr);

    if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE))) return 1;
    WNDCLASSEXW type = {};
    type.cbSize = sizeof type;
    type.lpfnWndProc = onEvent;
    type.hInstance = instance;
    type.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(1));
    type.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    type.hbrBackground = CreateSolidBrush(kBackground);
    type.lpszClassName = kClass;
    RegisterClassExW(&type);
    window = CreateWindowExW(0, kClass, L"Upres", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1280, 800,
                             nullptr, nullptr, instance, nullptr);
    if (!window) return 1;
    BOOL dark = TRUE;
    DwmSetWindowAttribute(window, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof dark);
    restorePlace(show);

    if (!startPython()) {
        complain(L"Part of Upres is missing. Install it again.");
        return 1;
    }
    if (!startView()) DestroyWindow(window);
    MSG message;
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    return 0;
}
