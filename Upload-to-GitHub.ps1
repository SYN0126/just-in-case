[CmdletBinding()]
param([switch]$Check, [switch]$Login)

$ErrorActionPreference = 'Stop'
$OutputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = $OutputEncoding

function Invoke-CheckedGit {
    param([string]$Failure, [string[]]$GitArguments)
    & $git @GitArguments
    if ($LASTEXITCODE -ne 0) { throw "$Failure (Git $LASTEXITCODE)" }
}

try {
    Set-Location -LiteralPath $PSScriptRoot
    $git = (Get-Command git.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
    $repoRoot = Invoke-CheckedGit '当前目录不是 Git 仓库' @('rev-parse', '--show-toplevel')
    if ([IO.Path]::GetFullPath($repoRoot) -ne $PSScriptRoot) {
        throw '请把两个脚本放在 just-in-case 的根目录。'
    }

    $fetchUrls = @(Invoke-CheckedGit '找不到 origin' @('remote', 'get-url', '--all', 'origin'))
    $pushUrls = @(Invoke-CheckedGit '找不到 origin 的推送地址' @('remote', 'get-url', '--push', '--all', 'origin'))
    $expectedUrl = '^https://github\.com/SYN0126/just-in-case(?:\.git)?/?$'
    if ($fetchUrls.Count -ne 1 -or $pushUrls.Count -ne 1 -or
        $fetchUrls[0] -notmatch $expectedUrl -or $pushUrls[0] -notmatch $expectedUrl) {
        throw 'origin 应指向 https://github.com/SYN0126/just-in-case.git，请检查 Git 远程配置。'
    }

    $proxyConfig = Get-ItemProperty -LiteralPath 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings' -ErrorAction SilentlyContinue
    $networkArgs = @()
    if ($proxyConfig.ProxyEnable -eq 1 -and $proxyConfig.ProxyServer) {
        $proxyEntries = $proxyConfig.ProxyServer -split ';' | ForEach-Object { $_.Trim() }
        $proxyAddress = $proxyEntries | Where-Object { $_ -match '^https=.+' } | Select-Object -First 1
        if (-not $proxyAddress) {
            $proxyAddress = $proxyEntries | Where-Object { $_ -match '^http=.+' -or ($_ -and $_ -notmatch '=') } | Select-Object -First 1
        }
        if ($proxyAddress) {
            $proxyUrl = $proxyAddress -replace '^(?:https|http)=', ''
            if ($proxyUrl -notmatch '^[a-z][a-z0-9+.-]*://') { $proxyUrl = "http://$proxyUrl" }
            $networkArgs = @('-c', "http.proxy=$proxyUrl", '-c', "remote.origin.proxy=$proxyUrl")
            $env:HTTPS_PROXY = $proxyUrl
            $env:HTTP_PROXY = $proxyUrl
            $env:NO_PROXY = 'localhost,127.0.0.1,::1'
        }
    }

    Write-Host '目标  https://github.com/SYN0126/just-in-case  [main]'
    if ($networkArgs.Count) {
        Write-Host '网络  使用 Windows 当前系统代理，代理软件可以保持规则模式。'
    } else {
        Write-Host '网络  沿用 Git 的网络配置。若连接失败，请开启代理软件的系统代理。'
    }

    if ($Login) {
        Invoke-CheckedGit 'GitHub 登录未完成' ($networkArgs + @('credential-manager', 'github', 'login', '--browser', '--force'))
        Write-Host '登录完成，请重新双击上传。'
        exit 0
    }

    if ($Check) {
        Invoke-CheckedGit '无法通过当前网络读取 GitHub 的 main 分支' ($networkArgs + @('ls-remote', '--exit-code', 'origin', 'refs/heads/main'))
        Write-Host 'GitHub 连接检查通过。'
        exit 0
    }

    $branch = Invoke-CheckedGit '无法读取本地分支' @('branch', '--show-current')
    if ($branch -ne 'main') { throw '请先切换到本地 main 分支。' }

    foreach ($operation in @('MERGE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD', 'rebase-merge', 'rebase-apply', 'sequencer')) {
        $operationPath = Invoke-CheckedGit '无法读取 Git 操作状态' @('rev-parse', '--git-path', $operation)
        if (Test-Path -LiteralPath $operationPath) { throw '仓库有尚未完成的 Git 操作，请先处理完再上传。' }
    }

    Invoke-CheckedGit '无法获取远程 main，请检查代理和 GitHub 连接' ($networkArgs + @('fetch', '--no-tags', 'origin', 'main'))
    & $git merge-base --is-ancestor FETCH_HEAD HEAD
    if ($LASTEXITCODE -ne 0) {
        throw '远程 main 有本地尚未合并的提交，请先同步，再双击重试。'
    }

    $changes = @(Invoke-CheckedGit '无法读取本地改动' @('-c', 'core.quotePath=false', 'status', '--porcelain=v1', '--untracked-files=all'))
    $ahead = @(Invoke-CheckedGit '无法读取待上传提交' @('log', '--oneline', 'FETCH_HEAD..HEAD'))
    if (-not $changes.Count -and -not $ahead.Count) {
        Write-Host '本地与 GitHub 已同步。'
        exit 0
    }

    if ($ahead.Count) {
        Write-Host '已有本地提交将一起上传：'
        $ahead | ForEach-Object { Write-Host "  $_" }
    }
    if ($changes.Count) {
        $author = Invoke-CheckedGit '无法读取提交作者' @('var', 'GIT_AUTHOR_IDENT')
        $committer = Invoke-CheckedGit '无法读取提交者' @('var', 'GIT_COMMITTER_IDENT')
        $noreplyPattern = '<(?:[0-9]+\+)?[a-z0-9-]+@users\.noreply\.github\.com>'
        if ($author -notmatch $noreplyPattern -or $committer -notmatch $noreplyPattern) {
            throw '请在本仓库设置 GitHub 提供的 noreply 提交邮箱，再重新上传。邮箱可在 github.com/settings/emails 查看。'
        }

        Write-Host '以下未忽略的新增、修改和删除将被提交到公开仓库：'
        $changes | ForEach-Object { Write-Host "  $_" }
        $message = Read-Host '输入提交说明，直接回车用时间，输入 /cancel 取消'
        if ($message -eq '/cancel') { exit 0 }
        if ([string]::IsNullOrWhiteSpace($message)) { $message = '更新算子 ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') }
    } else {
        $confirmation = Read-Host '直接回车上传已有提交，输入任意字符取消'
        if ($confirmation) { exit 0 }
    }

    $pushArgs = @('--no-follow-tags', 'origin', 'HEAD:refs/heads/main')
    $probeArgs = $networkArgs + @('push', '--dry-run', '--no-verify') + $pushArgs
    Invoke-CheckedGit '推送检查失败。如果 GitHub 拒绝登录，请运行 Upload-to-GitHub.cmd --login 登录有写权限的账号，再双击重试' $probeArgs

    if ($changes.Count) {
        Invoke-CheckedGit '暂存改动失败' @('add', '--all')
        $message | & $git -c i18n.commitEncoding=UTF-8 commit -F -
        if ($LASTEXITCODE -ne 0) { throw '创建本地提交失败，请查看上方 Git 提示。' }
    }

    Invoke-CheckedGit '推送失败。本地提交已保留，可检查网络、GitHub 登录或远程更新后重试' ($networkArgs + @('push') + $pushArgs)
    Write-Host '上传完成。' -ForegroundColor Green
    exit 0
} catch {
    Write-Host ('上传未完成：' + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
