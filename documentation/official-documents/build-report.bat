@echo off
rem Builds a report PDF under its submission name. Works from any folder.
rem build-report.bat (part 1) or build-report.bat 2
setlocal
set "PART=%~1"
if "%PART%"=="" set "PART=1"
set "JOB=Szymon-Swiderski-NCN-Raport-%PART%"
pushd "%~dp0"
if exist "%JOB%.pdf" del "%JOB%.pdf"
pdflatex -interaction=nonstopmode "-jobname=%JOB%" progress-report-0%PART%.tex >nul
pdflatex -interaction=nonstopmode "-jobname=%JOB%" progress-report-0%PART%.tex >nul
del "%JOB%.aux" "%JOB%.log" 2>nul
set "RESULT=0"
if exist "%JOB%.pdf" (echo Built %~dp0%JOB%.pdf) else (echo Build failed: %JOB%.pdf was not created& set "RESULT=1")
popd
exit /b %RESULT%
