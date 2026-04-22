"""Probe Box folder https://app.box.com/folder/364969240155 for listing."""
import requests, re, json

# This is a direct folder URL (not /s/ shared link) — different pattern
URL = 'https://app.box.com/folder/364969240155'

s = requests.Session()
s.headers['User-Agent'] = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0'

# Try fetching the folder page
r = s.get(URL, timeout=20, allow_redirects=True)
print('status:', r.status_code, 'final url:', r.url[:120])
print('len:', len(r.text))

# Check if redirected to a shared link or login
if 'login' in r.url.lower() or 'account' in r.url.lower():
    print('REQUIRES LOGIN — not a public folder')
else:
    # Try to extract postStreamData
    m = re.search(r'Box\.postStreamData\s*=\s*({.+?});\s*</script>', r.text, re.DOTALL)
    if m:
        psd = json.loads(m.group(1))
        print('postStreamData keys:', list(psd.keys()))
        for key, val in psd.items():
            if isinstance(val, dict):
                items = val.get('items', [])
                if items:
                    print(f'\n{key}: {len(items)} items')
                    total = 0
                    for it in items:
                        sz = it.get('itemSize', 0)
                        total += sz
                        print(f"  {it.get('type','?'):6} {it.get('id',''):>14}  {sz:>13,}  {it.get('name','?')}")
                    print(f'  total: {total:,} bytes ({total/1e9:.2f} GB)')
                else:
                    print(f'{key}: keys={list(val.keys())[:10]}')
    else:
        print('No postStreamData found')
        # Check for shared link pattern
        shared = re.search(r'shared_name["\']?\s*[:=]\s*["\']([^"\']+)', r.text)
        if shared:
            print('Found shared_name:', shared.group(1))
        # Show snippet
        print('Page snippet:', r.text[:500])
