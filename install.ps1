# NPU PIANO installer. The one line to run it is in README.md.
# Puts everything in %LOCALAPPDATA%\npu-fm-piano (or $env:NPU_PIANO_DIR). No administrator rights. Run it again to update.
& {
    $ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $dir = if ($env:NPU_PIANO_DIR) { $env:NPU_PIANO_DIR } else { Join-Path $env:LOCALAPPDATA 'npu-fm-piano' }
    $zip = 'https://github.com/ryugyosoft-max/npu-fm-piano/archive/refs/heads/main.zip'
    $uvZip = 'https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip'
    $uvSha = '4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f'
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('npu-piano-' + [guid]::NewGuid().ToString('N'))
    $old = @{}; foreach ($n in 'UV_PYTHON_INSTALL_DIR', 'UV_CACHE_DIR') { $old[$n] = [Environment]::GetEnvironmentVariable($n) }
    function Invoke-Checked($what, [scriptblock]$run) { $global:LASTEXITCODE = 0; & $run; if ($LASTEXITCODE -ne 0) { throw "$what に失敗しました (code $LASTEXITCODE)" } }
    try {
        New-Item -ItemType Directory -Force $tmp, $dir | Out-Null

        Write-Host '[1/4] ピアノ本体をダウンロード中...' -ForegroundColor Cyan
        Invoke-WebRequest $zip -OutFile "$tmp\app.zip" -UseBasicParsing
        Expand-Archive "$tmp\app.zip" "$tmp\app"
        $src = (Get-ChildItem "$tmp\app" -Directory | Select-Object -First 1).FullName
        try { Copy-Item "$src\*" $dir -Recurse -Force } catch { throw "ファイルを置けません。ピアノを開いていたら閉じてください: $_" }

        Write-Host '[2/4] Python を準備中...' -ForegroundColor Cyan
        $cmd = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cmd) { $uv = $cmd.Source } else {
            Invoke-WebRequest $uvZip -OutFile "$tmp\uv.zip" -UseBasicParsing
            if ((Get-FileHash "$tmp\uv.zip" -Algorithm SHA256).Hash -ne $uvSha) { throw 'uv の中身が一致しません' }
            Expand-Archive "$tmp\uv.zip" "$tmp\uv"; $uv = (Get-ChildItem "$tmp\uv" -Recurse -Filter uv.exe | Select-Object -First 1).FullName
            $env:UV_PYTHON_INSTALL_DIR = "$dir\python"; $env:UV_CACHE_DIR = "$tmp\cache"
        }
        $py = "$dir\venv\Scripts\python.exe"
        if (-not (Test-Path $py)) { Invoke-Checked 'Python の準備' { & $uv venv --quiet --python 3.11 "$dir\venv" } }

        Write-Host '[3/4] 部品を入れています...' -ForegroundColor Cyan
        Invoke-Checked '部品のインストール' { & $uv pip install --quiet --python $py -r "$dir\requirements.txt" }

        Write-Host '[4/4] 仕上げ中...' -ForegroundColor Cyan
        Invoke-Checked 'アイコンの作成' { & $py "$dir\launch.py" --icon "$dir\piano.ico" | Out-Null }
        $kind = & $py "$dir\launch.py" --check | Select-Object -Last 1
        # The instrument for music software (VST3), for this user only. It takes OpenVINO from here: the note says where.
        $vst = if ($env:NPU_PIANO_VST3_DIR) { $env:NPU_PIANO_VST3_DIR } else { Join-Path $env:LOCALAPPDATA 'Programs\Common\VST3' }
        $plug = Join-Path $vst 'NPU Piano.vst3'
        try {
            New-Item -ItemType Directory -Force $plug | Out-Null; Copy-Item "$dir\vst\NPU Piano.vst3\*" $plug -Recurse -Force
            [IO.File]::WriteAllText("$plug\Contents\Resources\openvino.txt", "$dir\venv\Lib\site-packages\openvino\libs")
            Write-Host "音楽ソフト用プラグイン (VST3): $plug"
        } catch { Write-Host "VST3 プラグインを置けませんでした。音楽ソフトを閉じて、もう一度実行してください: $($_.Exception.Message)" -ForegroundColor Yellow }
        if (-not $env:NPU_PIANO_NO_SHORTCUT) {
            $sh = New-Object -ComObject WScript.Shell
            foreach ($p in [Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs')) {
                $l = $sh.CreateShortcut((Join-Path $p 'NPU PIANO.lnk')); $l.TargetPath = "$dir\venv\Scripts\pythonw.exe"; $l.Arguments = "`"$dir\launch.py`""
                $l.WorkingDirectory = $dir; $l.IconLocation = "$dir\piano.ico"; $l.Save()
            }
        }
        if ($kind -eq 'NPU') { Write-Host 'できました。NPU で鳴ります。' -ForegroundColor Green }
        else { Write-Host 'できました。Intel NPU が見つからないので、CPU で鳴ります（同じ FM の音です）。' -ForegroundColor Green }
        if (-not $env:NPU_PIANO_NO_SHORTCUT) {
            Write-Host 'デスクトップの「NPU PIANO」から起動できます。'
            Start-Process "$dir\venv\Scripts\pythonw.exe" "`"$dir\launch.py`"" -WorkingDirectory $dir
        }
    } catch { Write-Host "インストールできませんでした: $($_.Exception.Message)" -ForegroundColor Red }
    finally {
        foreach ($n in @($old.Keys)) { [Environment]::SetEnvironmentVariable($n, $old[$n]) }
        Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}
