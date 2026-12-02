@echo off
rem agentctl wrapper for Windows: uses the project's .venv if it exists.
set "ROOT=%~dp0.."
if exist "%ROOT%\.venv\Scripts\python.exe" (
  "%ROOT%\.venv\Scripts\python.exe" "%~dp0agentctl.py" %*
) else (
  python "%~dp0agentctl.py" %*
)
