#!/bin/bash
set -euo pipefail

fail() {
    printf '同步未完成  %s\n' "$1" >&2
    exit 1
}

configure_proxy() {
    network_args=()
    if [ -n "${HTTPS_PROXY:-${https_proxy:-${ALL_PROXY:-${all_proxy:-${HTTP_PROXY:-${http_proxy:-}}}}}}" ]; then
        return
    fi

    local settings kind enabled host port proxy
    settings=$(scutil --proxy 2>/dev/null || true)
    for kind in HTTPS HTTP SOCKS; do
        enabled=$(awk -v key="${kind}Enable" '$1 == key {print $3; exit}' <<< "$settings")
        [ "$enabled" = 1 ] || continue
        host=$(awk -v key="${kind}Proxy" '$1 == key {print $3; exit}' <<< "$settings")
        port=$(awk -v key="${kind}Port" '$1 == key {print $3; exit}' <<< "$settings")
        [ -n "$host" ] && [[ "$port" =~ ^[0-9]+$ ]] || continue
        case "$host" in *:*) host="[$host]" ;; esac
        if [ "$kind" = SOCKS ]; then
            proxy="socks5h://$host:$port"
        else
            proxy="http://$host:$port"
        fi
        network_args=(-c "remote.origin.proxy=$proxy")
        break
    done
}

[ "$#" -le 1 ] || fail "用法：$0 [just-in-case 仓库目录]"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "${1:-$script_dir/../just-in-case}" || fail '找不到 just-in-case 仓库目录。'
repo=$(pwd -P)
root=$(git rev-parse --show-toplevel) || fail '指定目录不是 Git 仓库。'
[ "$(cd -- "$root" && pwd -P)" = "$repo" ] || fail '请指定 just-in-case 仓库的根目录。'
origin=$(git remote get-url origin) || fail '找不到 origin。'
case "$origin" in
    https://github.com/*) slug=${origin#https://github.com/} ;;
    git@github.com:*) slug=${origin#git@github.com:} ;;
    ssh://git@github.com/*) slug=${origin#ssh://git@github.com/} ;;
    *) fail 'origin 应指向 GitHub 上的 SYN0126/just-in-case。' ;;
esac
slug=${slug%/}
[ "${slug%.git}" = SYN0126/just-in-case ] || fail 'origin 应指向 GitHub 上的 SYN0126/just-in-case。'
[ "$(git branch --show-current)" = main ] || fail '请先切换到本地 main 分支。'

git_dir=$(git rev-parse --absolute-git-dir)
lock="$git_dir/just-in-case-sync.lock"
mkdir -- "$lock" || fail '无法取得同步锁。请确认没有另一个同步正在运行。'
trap 'rmdir -- "$lock" || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for operation in MERGE_HEAD CHERRY_PICK_HEAD REVERT_HEAD rebase-merge rebase-apply sequencer BISECT_START; do
    if [ -e "$git_dir/$operation" ]; then
        fail '仓库有尚未完成的 Git 操作，请先处理完再同步。'
    fi
done

configure_proxy
printf '获取远端 main  %s\n' "$repo"
git ${network_args[@]+"${network_args[@]}"} fetch --no-tags origin '+refs/heads/main:refs/remotes/origin/main' ||
    fail '获取远端 main 失败，请检查网络和代理。'
target=$(git rev-parse --verify FETCH_HEAD)
head=$(git rev-parse --verify HEAD)

if git merge-base --is-ancestor "$head" "$target"; then
    :
else
    [ "$?" -eq 1 ] || fail '无法检查本地提交是否包含在远端历史中。'
    git update-ref "refs/heads/backup/just-in-case/$head" "$head"
    printf '本地提交已保存在 backup/just-in-case/%s\n' "$head"
fi

changes=$(git status --porcelain=v1 --untracked-files=normal)
if [ -n "$changes" ]; then
    # Stash resets HEAD and could overwrite an ignored file replacing a staged deletion.
    deleted_paths=()
    while IFS= read -r -d '' path; do
        deleted_paths+=("$path")
    done < <(git diff --cached --no-renames --diff-filter=D --name-only -z)
    if [ -n "${deleted_paths[0]:-}" ]; then
        while IFS= read -r -d '' ignored_path; do
            ignored_path=${ignored_path%/}
            for deleted_path in "${deleted_paths[@]}"; do
                case "$ignored_path" in
                    "$deleted_path"|"$deleted_path"/*) fail "暂存的删除与本地忽略文件冲突  $ignored_path。请先移走这个文件再同步。" ;;
                esac
                case "$deleted_path" in
                    "$ignored_path"/*) fail "暂存的删除与本地忽略文件冲突  $ignored_path。请先移走这个文件再同步。" ;;
                esac
            done
        done < <(git ls-files --others --ignored --exclude-standard --directory -z)
    fi
    git stash push --include-untracked --message "just-in-case sync $(date '+%Y-%m-%d %H:%M:%S')"
    stash=$(git rev-parse --verify refs/stash)
    printf '原有本地改动已保存到 Git stash  %s\n' "$stash"
    changes=$(git status --porcelain=v1 --untracked-files=normal)
    [ -z "$changes" ] || fail '仍有无法自动备份的本地文件，请处理后再同步。'
fi

# Reset main only if checkout can safely update the working tree.
git checkout --no-overwrite-ignore -B main "$target" ||
    fail '无法覆盖到远端版本，请查看上方 Git 信息。'
revision=$(git rev-parse --short HEAD)
printf '同步完成  main %s\n' "$revision"
