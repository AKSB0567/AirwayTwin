"""Page through Box folder using pageNumber."""
import requests, re, json

shared_name = '81tpohs8rm45vis4hemf9objo0qboduy'
sub_id = '286822826102'

s = requests.Session()
s.headers['User-Agent'] = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0'

def fetch(page):
    url = f'https://umkc.app.box.com/s/{shared_name}/folder/{sub_id}?page={page}'
    r = s.get(url, timeout=20)
    m = re.search(r'Box\.postStreamData\s*=\s*({.+?});\s*</script>', r.text, re.DOTALL)
    if not m:
        return None
    blob = json.loads(m.group(1))
    return blob.get('/app-api/enduserapp/shared-folder', {})

# First page to see pageCount
sf = fetch(1)
print('pageCount:', sf.get('pageCount'), 'pageNumber:', sf.get('pageNumber'),
      'items:', len(sf.get('items', [])))

all_items = list(sf.get('items', []))
total_pages = sf.get('pageCount', 1)
for p in range(2, total_pages + 1):
    sf2 = fetch(p)
    items = sf2.get('items', [])
    print(f'page {p}: {len(items)} items')
    all_items.extend(items)

# Dedup
seen, uniq = set(), []
for it in all_items:
    if it['id'] not in seen:
        seen.add(it['id'])
        uniq.append(it)

print(f'\nTotal unique items: {len(uniq)}')
total_size = 0
for it in uniq:
    sz = it.get('itemSize', 0)
    total_size += sz
    print(f"{it['type']:6} {it['id']:>14}  {sz:>13,}  {it['name']}")
print(f'\nTotal: {total_size:,} bytes ({total_size/1e9:.2f} GB)')

with open('box_listing.json', 'w') as f:
    json.dump(uniq, f, indent=2)
print('Saved to box_listing.json')
