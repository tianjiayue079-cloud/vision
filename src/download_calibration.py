"""仅下载官方 samples/data 中名称匹配 left*.jpg 的图片。"""
import json
import urllib.request
from common import ROOT

def main():
    req = urllib.request.Request('https://api.github.com/repos/opencv/opencv/contents/samples/data?ref=4.x',headers={'User-Agent':'vision-homework'})
    entries = json.load(urllib.request.urlopen(req,timeout=60))
    folder = ROOT/'data/calibration'
    folder.mkdir(parents=True,exist_ok=True)
    sources = []
    for entry in entries:
        name = entry['name']
        if name.startswith('left') and name.endswith('.jpg'):
            target = folder/name
            if not target.exists():
                target.write_bytes(urllib.request.urlopen(entry['download_url'],timeout=60).read())
            sources.append(dict(file=name,url=entry['download_url'],sha=entry['sha']))
            print(name,flush=True)
    (folder/'sources.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')

if __name__ == '__main__':
    main()
