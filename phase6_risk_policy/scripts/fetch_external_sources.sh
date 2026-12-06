#!/usr/bin/env bash
# Fetch the external sources used in Phase 6 at the exact versions analysed (6 Dec 2026).
set -euo pipefail
dest=${1:-external}
mkdir -p "$dest"
git clone -q https://github.com/elastic/detection-rules.git "$dest/detection-rules"
git -C "$dest/detection-rules" checkout -q 02b530e75d17ecd92ff14a9adf2a5de912a685bf
git clone -q https://github.com/SigmaHQ/sigma.git "$dest/sigma"
git -C "$dest/sigma" checkout -q 89d7fbec8e1702391a9ac36a685b9afacecd22f3
curl -sL -o "$dest/enterprise-attack.json" \
  "https://raw.githubusercontent.com/mitre/cti/ATT%26CK-v20.1/enterprise-attack/enterprise-attack.json"
echo "enterprise-attack.json sha256 (expected f92e8ec8b0e6f56f...):"
sha256sum "$dest/enterprise-attack.json"
