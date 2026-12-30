from crisissignal.archives.fetch_more import MORE
from crisissignal.models.build import BASE,load,tokens,TARGET
import re,json

US=re.compile(r'\b(?:florida|miami|key west|tampa|orlando|jacksonville|naples florida|fort lauderdale|fort myers|floridakeys|floridastrong|puerto rico|puertorico|san juan|puerto ricans?|puerto rican|puertoricans|usvi|u s virgin islands|us virgin islands|st croix|north carolina|south carolina|carolinas|wilmington|charleston|georgia|savannah|outer banks|ocracoke|myrtle beach|virginia|united states|usa|daytona beach|palm beach|brevard|broward|dade county|hilton head|marathon fl|jacksonville fl|hialeah|port st lucie|sanjuan)\b')
OTHER=re.compile(r'\b(?:bahamas|bahama|bahamian|bahamians|abaco|nassau|haiti|haitian|cuba|cuban|dominican|dominica|barbuda|barbados|british virgin|bvi|st martin|st maarten|canada|bermuda|jamaica|turks and caicos|guadeloupe|st lucia|antigua|nova scotia)\b')

def eligible(words):
    text=' '.join(words)
    return bool(US.search(text) and not OTHER.search(text))

def expanded():
    old=load()
    seen={tuple(r['words']) for split in old for r in split}
    ids={r['tweet_id'] for split in old for r in split}
    extra={e:[] for e in MORE}
    for e in MORE:
        for split in ['train','dev','test']:
            for r in json.loads((BASE/e/(split+'.json')).read_text()):
                w=tokens(r['tweet_text'])
                key=tuple(w)
                uid=str(r['tweet_id'])
                if key in seen or uid in ids or not eligible(w): continue
                seen.add(key)
                ids.add(uid)
                extra[e].append(dict(event=e,words=w,label=r['class_label'],y=int(r['class_label']==TARGET),tweet_id=uid,split=split))
    return old,extra

if __name__=='__main__':
    old,extra=expanded()
    for e,rows in extra.items():
        print(e,len(rows),sum(r['y'] for r in rows))
