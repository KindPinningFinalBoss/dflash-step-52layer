@echo off
setlocal
set "VC=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VC%" goto missing
call "%VC%" >nul
cl /nologo /O2 /arch:AVX2 /LD /Fo:"%~dp0cpu_avx2_morsel.obj" /Fe:"%~dp0cpu_avx2_morsel.dll" "%~dp0cpu_avx2_morsel.c"
exit /b %errorlevel%
:missing
echo Visual Studio 2022 BuildTools vcvars64.bat not found: %VC%
exit /b 1
