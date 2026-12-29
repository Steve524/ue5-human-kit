@echo off
rem Run in an x64 MSVC developer shell. Pass Alembic and Imath install roots and library paths.
if "%~4"=="" exit /b 2
cl /nologo /EHsc /O2 /MD /std:c++17 /I"%~1\include" /I"%~2\include" /I"%~2\include\Imath" "%~dp0hair_abc.cpp" /Fo"%~dp0tool\hair_abc.obj" /Fe"%~dp0tool\hair_abc.exe" /link "%~3" "%~4"
