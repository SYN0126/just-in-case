@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem The PowerShell payload below keeps the updater in a single CMD file.
set "JUST_IN_CASE_SYNC_SCRIPT=%~f0"
set "JUST_IN_CASE_SYNC_REPO=%~1"
if /i "%~1"=="--no-pause" set "JUST_IN_CASE_SYNC_REPO=%~2"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -Command "$ErrorActionPreference = 'Stop'; $source = [IO.File]::ReadAllText($env:JUST_IN_CASE_SYNC_SCRIPT, [Text.Encoding]::UTF8); $parts = $source -split '(?m)^# POWERSHELL_PAYLOAD\r?$', 2; $global:LASTEXITCODE = 0; & ([ScriptBlock]::Create($parts[1])) -ScriptPath $env:JUST_IN_CASE_SYNC_SCRIPT -Repository $env:JUST_IN_CASE_SYNC_REPO; exit $LASTEXITCODE"
set "syncResult=%ERRORLEVEL%"
if /i not "%~1"=="--no-pause" pause
exit /b %syncResult%
# POWERSHELL_PAYLOAD
[CmdletBinding()]
param([string]$ScriptPath, [string]$Repository)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$lockPath = $null
$lockAcquired = $false

function Invoke-Git {
    param([Parameter(ValueFromRemainingArguments)][string[]]$GitArgs)
    & $git -C $repo @GitArgs
    if ($LASTEXITCODE -ne 0) { throw ('Git 操作失败（退出码 {0}）。请查看上方信息。' -f $LASTEXITCODE) }
}

function Get-NetworkOptions {
    if ($env:HTTPS_PROXY -or $env:ALL_PROXY -or $env:HTTP_PROXY) { return }
    $settings = Get-ItemProperty -LiteralPath 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings' -ErrorAction SilentlyContinue
    if ($settings.ProxyEnable -ne 1 -or -not $settings.ProxyServer) { return }

    $entries = $settings.ProxyServer -split ';' | ForEach-Object { $_.Trim() }
    $proxy = $entries | Where-Object { $_ -match '^https=.+' } | Select-Object -First 1
    if (-not $proxy) {
        $proxy = $entries | Where-Object { $_ -match '^http=.+' -or ($_ -and $_ -notmatch '=') } | Select-Object -First 1
    }
    if ($proxy) {
        $proxy = $proxy -replace '^https?=', ''
        if ($proxy -notmatch '^[a-z][a-z0-9+.-]*://') { $proxy = "http://$proxy" }
        '-c'
        "remote.origin.proxy=$proxy"
    }
}

try {
    if (-not $Repository) {
        $Repository = Join-Path (Split-Path -Parent (Split-Path -Parent $ScriptPath)) 'just-in-case'
    }
    $git = (Get-Command git.exe -CommandType Application | Select-Object -First 1).Source
    $repo = (Resolve-Path -LiteralPath $Repository).ProviderPath
    $root = Invoke-Git rev-parse --show-toplevel
    if ([IO.Path]::GetFullPath($root) -ne [IO.Path]::GetFullPath($repo)) {
        throw '请指定 just-in-case 仓库的根目录。'
    }
    $origin = Invoke-Git remote get-url origin
    if ($origin -notmatch '^(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)SYN0126/just-in-case(?:\.git)?/?$') {
        throw 'origin 应指向 GitHub 上的 SYN0126/just-in-case。'
    }
    if ((Invoke-Git branch --show-current) -ne 'main') { throw '请先切换到本地 main 分支。' }

    $gitDir = Invoke-Git rev-parse --absolute-git-dir
    $lockPath = Join-Path $gitDir 'just-in-case-sync.lock'
    $null = New-Item -ItemType Directory -Path $lockPath -ErrorAction Stop
    $lockAcquired = $true
    foreach ($operation in @('MERGE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD', 'rebase-merge', 'rebase-apply', 'sequencer', 'BISECT_START')) {
        if (Test-Path -LiteralPath (Join-Path $gitDir $operation)) {
            throw '仓库有尚未完成的 Git 操作，请先处理完再同步。'
        }
    }

    Write-Host "获取远端 main  $repo"
    $fetchArgs = @(Get-NetworkOptions) + @('fetch', '--no-tags', 'origin', '+refs/heads/main:refs/remotes/origin/main')
    Invoke-Git @fetchArgs
    $target = Invoke-Git rev-parse --verify FETCH_HEAD
    $head = Invoke-Git rev-parse --verify HEAD

    & $git -C $repo merge-base --is-ancestor $head $target
    switch ($LASTEXITCODE) {
        0 { }
        1 {
            $backup = "refs/heads/backup/just-in-case/$head"
            Invoke-Git update-ref $backup $head
            Write-Host "本地提交已保存在 backup/just-in-case/$head"
        }
        default { throw '无法检查本地提交是否包含在远端历史中。' }
    }

    if (Invoke-Git status --porcelain=v1 --untracked-files=normal) {
        # Stash resets HEAD and could overwrite an ignored file replacing a staged deletion.
        $deletedPaths = @(Invoke-Git -c core.quotePath=false diff --cached --no-renames --diff-filter=D --name-only)
        if ($deletedPaths.Count) {
            $ignoredPaths = @(Invoke-Git -c core.quotePath=false ls-files --others --ignored --exclude-standard --directory)
            foreach ($deletedPath in $deletedPaths) {
                foreach ($ignoredPath in $ignoredPaths) {
                    $ignored = $ignoredPath.TrimEnd('/')
                    if ($deletedPath -eq $ignored -or
                        $deletedPath.StartsWith("$ignored/", [StringComparison]::OrdinalIgnoreCase) -or
                        $ignored.StartsWith("$deletedPath/", [StringComparison]::OrdinalIgnoreCase)) {
                        throw "暂存的删除与本地忽略文件冲突  $ignoredPath。请先移走这个文件再同步。"
                    }
                }
            }
        }
        Invoke-Git stash push --include-untracked --message ('just-in-case sync ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
        $stash = Invoke-Git rev-parse --verify refs/stash
        Write-Host "原有本地改动已保存到 Git stash  $stash"
        if (Invoke-Git status --porcelain=v1 --untracked-files=normal) {
            throw '仍有无法自动备份的本地文件，请处理后再同步。'
        }
    }

    # Reset main only if checkout can safely update the working tree.
    Invoke-Git checkout --no-overwrite-ignore -B main $target
    $revision = Invoke-Git rev-parse --short HEAD
    Write-Host "同步完成  main $revision" -ForegroundColor Green
} catch {
    Write-Host ('同步未完成  ' + $_.Exception.Message) -ForegroundColor Red
    exit 1
} finally {
    if ($lockAcquired) { Remove-Item -LiteralPath $lockPath -ErrorAction SilentlyContinue }
}

exit 0
