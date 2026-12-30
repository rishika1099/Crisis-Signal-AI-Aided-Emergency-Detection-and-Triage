from concurrent.futures import ThreadPoolExecutor
from crisissignal.archives.fetch_us import fetch

MORE=['hurricane_matthew_2016','hurricane_dorian_2019','hurricane_irma_2017','hurricane_maria_2017']
if __name__=='__main__':
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,[f'{e}/{s}.json' for e in MORE for s in ['train','dev','test']]))
