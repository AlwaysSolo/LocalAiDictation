Option Explicit
Dim fso, shell, repoDir, pythonwPath
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
repoDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonwPath = fso.BuildPath(repoDir, ".venv\Scripts\pythonw.exe")
If Not fso.FileExists(pythonwPath) Then
    MsgBox "LocalFlow virtual environment not found:" & vbCrLf & pythonwPath, vbCritical, "LocalFlow"
    WScript.Quit 1
End If
shell.CurrentDirectory = repoDir
shell.Run """" & pythonwPath & """ -m src.ui.app", 0, False
