#!/usr/bin/env bash
# Paradigm Sprite Forge - set up inside WSL (Windows' built-in Linux).
# Used when Windows Smart App Control blocks unsigned Windows programs:
# Linux programs inside WSL aren't checked by it, and WSL itself is Microsoft's.
#
# Run inside Ubuntu on WSL:
#   curl -LsSf https://raw.githubusercontent.com/y-dechrau/paradigm-sprite-forge/main/wsl/setup.sh | bash
# Running it again updates the app and keeps your models and sprites.
set -euo pipefail
REPO="y-dechrau/paradigm-sprite-forge"
BRANCH="${PSF_BRANCH:-main}"
APP="$HOME/paradigm-sprite-forge"
step() { printf '\n\033[33m==> %s\033[0m\n' "$*"; }

step "Getting the latest Paradigm Sprite Forge"
tmp="$(mktemp -d)"
curl -fsSL "https://github.com/$REPO/archive/refs/heads/$BRANCH.tar.gz" | tar -xz -C "$tmp"
mkdir -p "$APP"
src="$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -n1)"
# replace the code but keep .venv
find "$APP" -mindepth 1 -maxdepth 1 ! -name .venv -exec rm -rf {} +
cp -a "$src"/. "$APP"/
rm -rf "$tmp"
chmod +x "$APP"/wsl/*.sh

# Some home routers drop the newer, larger "post-quantum" secure connections
# that recent Ubuntu opens by default, so downloads hang. Only if that happens,
# switch this Linux to the standard kind (Windows itself is not affected).
if ! curl -fsS --max-time 25 -o /dev/null https://huggingface.co/api/models/nerijs/pixel-art-xl; then
  step "Downloads look blocked; switching to standard secure connections"
  if [ -d /etc/ssl/openssl.conf.d ] && [ -w /etc/ssl/openssl.conf.d ]; then
    printf '[openssl_init]\nssl_conf = psf_ssl\n[psf_ssl]\nsystem_default = psf_tls\n[psf_tls]\nGroups = X25519:secp256r1:secp384r1\n' \
      > /etc/ssl/openssl.conf.d/90-classic-tls-groups.cnf || true
  fi
  mkdir -p "$HOME/.config"
  printf 'export UV_SYSTEM_CERTS=1\nexport HF_HUB_DISABLE_XET=1\n' > "$HOME/.config/psf-network.sh"
fi
[ -f "$HOME/.config/psf-network.sh" ] && . "$HOME/.config/psf-network.sh"

if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  step "Getting the Python installer helper (uv)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

cd "$APP"
if [ ! -x .venv/bin/python ]; then
  step "Setting up Python 3.12"
  uv venv --python 3.12 .venv
fi
step "Installing PyTorch for NVIDIA graphics cards (about 3 GB, this is the slow part)"
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
step "Installing the picture libraries"
uv pip install --python .venv/bin/python -r requirements.txt

step "Checking the graphics card"
.venv/bin/python -c "import torch; ok=torch.cuda.is_available(); print('Graphics card:', torch.cuda.get_device_name(0) if ok else 'NOT FOUND (the app will run in demo mode)')"

step "Adding the desktop icon on Windows"
win_local="$(wslpath "$(cmd.exe /c 'echo %LOCALAPPDATA%' </dev/null 2>/dev/null | tr -d '\r')")"
mkdir -p "$win_local/ParadigmSpriteForge"
cp windows/icon.ico "$win_local/ParadigmSpriteForge/icon.ico"
icon_win="$(wslpath -w "$win_local/ParadigmSpriteForge/icon.ico")"
distro="${WSL_DISTRO_NAME:-Ubuntu}"
powershell.exe -NoProfile -Command "
  \$ws = New-Object -ComObject WScript.Shell;
  \$lnk = \$ws.CreateShortcut([IO.Path]::Combine([Environment]::GetFolderPath('Desktop'), 'Paradigm Sprite Forge.lnk'));
  \$lnk.TargetPath = \"\$env:WINDIR\\System32\\wsl.exe\";
  \$lnk.Arguments = '-d $distro --cd ~ -- bash -lc \"~/paradigm-sprite-forge/wsl/start.sh\"';
  \$lnk.IconLocation = '$icon_win,0';
  \$lnk.WindowStyle = 7;
  \$lnk.Description = 'Make game sprites, animations and tilesets';
  \$lnk.Save()" </dev/null

step "All done! Double-click \"Paradigm Sprite Forge\" on your Windows desktop."
