"""Cache filing-dated SEC SIC history; download only SUB members of quarterly ZIPs."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile

import pandas as pd
import requests


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RemoteZip:
    """Seekable HTTP ranges, capped at four requests/second; ZIP verifies member CRC."""
    def __init__(self,url,session):
        self.url,self.session=url,session
        self.position=0
        self.blocks=[]
        self.requests=0
        self.bytes=0
        tail=self.fetch('-65557')
        self.size=int(tail.headers['Content-Range'].split('/')[-1])
        start=self.size-len(tail.content)
        self.blocks.append((start,tail.content))

    def fetch(self,span):
        for attempt in range(4):
            time.sleep(.25)
            response=self.session.get(self.url,headers={'Range':'bytes='+span},timeout=45)
            self.requests+=1;self.bytes+=len(response.content)
            if response.status_code in [429,500,502,503,504] and attempt<3:
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            if response.status_code!=206:
                raise ValueError('Server did not honor range request: '+self.url)
            return response

    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self,size=-1):
        start=self.position
        size=self.size-start if size<0 else min(size,self.size-start)
        if size<=0:
            return b''
        end=start+size
        for offset,block in self.blocks:
            if offset<=start and end<=offset+len(block):
                self.position=end
                return block[start-offset:end-offset]
        response=self.fetch(f'{start}-{end-1}')
        if response.headers['Content-Range'].split('/')[0]!=f'bytes {start}-{end-1}':
            raise ValueError('Unexpected Content-Range')
        block=response.content
        if len(block)!=size:
            raise ValueError('Short range response')
        self.blocks.append((start,block));self.position=end
        return block


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-year',type=int,default=2009)
    parser.add_argument('--last-year',type=int,default=2022)
    parser.add_argument('--user-agent',default=os.getenv('SEC_USER_AGENT'))
    args=parser.parse_args()
    if not args.user_agent:
        email=subprocess.check_output(['git','config','user.email'],text=True,cwd=Path(__file__).parent).strip()
        args.user_agent='Accounting research '+email
    if '@' not in args.user_agent:
        parser.error('Provide --user-agent with an application name and contact email')
    root=Path(__file__).resolve().parent/'data/accounting_ml_industry_history'
    raw=root/'submissions';raw.mkdir(parents=True,exist_ok=True)
    session=requests.Session();session.headers['User-Agent']=args.user_agent
    records=[];tables=[]
    for year in range(args.first_year,args.last_year+1):
        for quarter in range(1,5):
            name=f'{year}q{quarter}'
            path=raw/(name+'.tsv.gz');metadata=raw/(name+'.json')
            if not path.exists():
                url=f'https://www.sec.gov/files/dera/data/financial-statement-data-sets/{name}.zip'
                remote=RemoteZip(url,session)
                with zipfile.ZipFile(remote) as archive:
                    info=archive.getinfo('sub.txt')
                    body=archive.read(info)
                path.write_bytes(gzip.compress(body,mtime=0))
                record=dict(quarter=name,url=url,requests=remote.requests,downloaded_bytes=remote.bytes,
                    full_archive_bytes=remote.size,member_crc=info.CRC,member_bytes=len(body),sha256=digest(path))
                metadata.write_text(json.dumps(record,indent=2))
            record=json.loads(metadata.read_text())
            assert digest(path)==record['sha256']
            table=pd.read_csv(path,sep='\t',dtype=str,keep_default_na=False,
                usecols=['adsh','cik','name','sic','form','filed','accepted'])
            tables.append(table);records.append(record)
            print(name,len(table),'filings;',record['downloaded_bytes'],'bytes downloaded',flush=True)
    table=pd.concat(tables,ignore_index=True).drop_duplicates()
    if table.adsh.duplicated().any():
        raise ValueError('Conflicting accession records')
    path=root/'industry_history.csv.gz'
    table.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    manifest=dict(retrieved_at=datetime.now(timezone.utc).isoformat(),
        source='SEC Financial Statement Data Sets SUB.sic: EDGAR assignment as of filing submission date',
        documentation='https://www.sec.gov/files/financial-statement-data-sets.pdf',
        quarters=records,rows=len(table),sha256=digest(path),script_sha256=digest(Path(__file__)))
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Finished',len(records),'quarters,',len(table),'filings;',sum(x['downloaded_bytes'] for x in records),'bytes',flush=True)


if __name__=='__main__':
    main()
