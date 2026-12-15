// Launch the embedded CPython beside this executable. Keep the caller's cwd,
// inherited streams, original quoting and Unicode arguments, including empty ones.
#define UNICODE
#define _UNICODE
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>
#ifdef GUI
#define INTERPRETER L"_internal\\pythonw.exe"
#else
#define INTERPRETER L"_internal\\python.exe"
#endif
static wchar_t python[32768], command[32768];

static int launch(void) {
    DWORD n = GetModuleFileNameW(NULL, python, 32768);
    if (!n || n >= 32768) return ERROR_FILENAME_EXCED_RANGE;
    wchar_t *tail = wcsrchr(python, L'\\');
    if (!tail || (tail - python) + 1 + wcslen(INTERPRETER) >= 32768)
        return ERROR_FILENAME_EXCED_RANGE;
    wcscpy(tail + 1, INTERPRETER);
    const wchar_t *args = GetCommandLineW();
    int quoted = 0;
    while (*args) {
        if (*args == L'"') quoted = !quoted;
        if (!quoted && (*args == L' ' || *args == L'\t')) break;
        ++args;
    }
    const wchar_t prefix[] = L"\" -I -B -X utf8 -m virtlab";
    if (1 + wcslen(python) + wcslen(prefix) + wcslen(args) >= 32768)
        return ERROR_FILENAME_EXCED_RANGE;
    wcscpy(command, L"\"");
    wcscat(command, python);
    wcscat(command, prefix);
    wcscat(command, args);
    STARTUPINFOW info = {0};
    PROCESS_INFORMATION process = {0};
    info.cb = sizeof(info);
    if (!CreateProcessW(python, command, NULL, NULL, TRUE, 0, NULL, NULL, &info, &process)) {
        DWORD error = GetLastError();
#ifdef GUI
        MessageBoxW(NULL, L"Cannot start the embedded Python runtime. Extract the complete VirtLab folder.", L"VirtLab", MB_ICONERROR);
#endif
        return (int)error;
    }
    CloseHandle(process.hThread);
    DWORD code = 1;
    if (WaitForSingleObject(process.hProcess, INFINITE) == WAIT_OBJECT_0)
        GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hProcess);
    return (int)code;
}
#ifdef GUI
int WINAPI WinMain(HINSTANCE app, HINSTANCE prev, LPSTR line, int show) { return launch(); }
#else
int main(void) { return launch(); }
#endif
