"""Слепой разбор H1. Порядок неизменен, решение фиксируется перед раскрытием."""
from contextlib import closing
import sqlite3

from market_data.snapshots import digest,now,readonly
from research.m1 import csv_bytes


class Conflict(ValueError):
    pass


def opaque(key,i,card):
    return digest([key,i,card["id"]])


def read(conn,key,cards):
    rows=conn.execute("SELECT seq,token,choice,stamp FROM answers WHERE edition=? ORDER BY seq",(key,))
    history=[]
    for i,token,choice,stamp in rows:
        if i!=len(history) or i>=len(cards) or token!=opaque(key,i,cards[i]) or choice not in (-1,0,1):
            raise ValueError("Нарушена последовательность решений")
        answer=cards[i]["answer"]
        algo,move=answer["algorithm"],answer["move"]
        history.append(dict(number=i+1,stamp=stamp,symbol=answer["symbol"],date=answer["date"],
            until=answer["until"],choice=choice,algorithm=algo,move=move,
            person=move*choice if move is not None else None,model=move*algo if move is not None else None))
    return history


def history(path,key,cards):
    if not path.exists():
        return []
    with closing(readonly(path)) as conn:
        return read(conn,key,cards)


def state(key,cards,items):
    n=len(items)
    current=None if n==len(cards) else dict(token=opaque(key,n,cards[n]),history=cards[n]["history"])
    last=None if not items else dict(**cards[n-1]["answer"],history=cards[n-1]["history"],
                                    choice=items[-1]["choice"])
    complete=[x for x in items if x["move"] is not None]
    def avg(k):
        return round(sum(x[k] for x in complete)/len(complete),5) if complete else None
    return dict(current=current,done=n,total=len(cards),last=last,complete=len(complete),
        matches=sum(x["choice"]==x["algorithm"] for x in items),
        skips=sum(x["choice"]==0 for x in items),person=avg("person"),model=avg("model"))


def submit(path,key,cards,token,choice):
    if type(choice) is not int or choice not in (-1,0,1):
        raise ValueError("Неизвестный ответ")
    path.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(path,timeout=5)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS answers (
            edition TEXT NOT NULL, seq INTEGER NOT NULL, token TEXT NOT NULL,
            choice INTEGER NOT NULL CHECK(choice IN (-1,0,1)), stamp TEXT NOT NULL,
            PRIMARY KEY(edition,seq), UNIQUE(edition,token))""")
        n=len(read(db,key,cards))
        if n>=len(cards) or token!=opaque(key,n,cards[n]):
            raise Conflict("Карточка уже закрыта или открыта другая версия")
        db.execute("INSERT INTO answers VALUES (?,?,?,?,?)",(key,n,token,choice,now().isoformat()))
        saved=read(db,key,cards)
    return state(key,cards,saved)


def export(path,key,cards):
    return csv_bytes(history(path,key,cards))
