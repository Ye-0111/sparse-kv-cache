# 唯一小提醒：以后 Codex 插件自动更新版本号时（目录里的 26.1201.41126 变了），如果某天又提示加载不了，把上面脚本里的版本号路径更新成新版本重跑一次即可。
DIR="/home/cics/zmy/.remote-server/.vscode-server/extensions/openai.chatgpt-26.1201.41126/bin/linux-x86_64"
[ ! -f "$DIR/codex.real" ] && mv "$DIR/codex" "$DIR/codex.real"

cat << 'EOF' > "$DIR/codex"
#!/usr/bin/env bash
export HTTP_PROXY="http://127.0.0.1:29173"
export HTTPS_PROXY="http://127.0.0.1:29173"
export http_proxy="http://127.0.0.1:29173"
export https_proxy="http://127.0.0.1:29173"
export NO_PROXY="localhost,127.0.0.1,::1"
export no_proxy="localhost,127.0.0.1,::1"
export CODEX_HOME="/home/cics/zmy/.codex"
exec "$(dirname "$0")/codex.real" "$@"
EOF

chmod +x "$DIR/codex"
# 只结束你自己目录里的旧进程，绝不影响别人
pkill -f "/home/cics/zmy/.remote-server.*codex" || true