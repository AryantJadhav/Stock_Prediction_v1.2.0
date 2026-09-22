"""Restart-safe contextual TFRecord generation with atomic chunk commits."""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import mysql.connector
import numpy as np
import pandas as pd
import tensorflow as tf
from .contextual_tfrecord_builder import CompanyContext, bytes_feature, ints_feature, load_company_context
from .features import direction_label, gaf_channels
from .tfrecord_builder import load_ohlcv, purged_split, raw_window_hash, resample_ohlcv

def state_path(output: Path, timeframe: str, symbol: str) -> Path: return output / f"timeframe={timeframe}" / f"symbol={symbol.upper()}" / "build-state.json"
def read_state(path: Path, config: dict) -> set[int]:
    if not path.exists(): return set()
    state=json.loads(path.read_text(encoding="utf-8"))
    if state.get("config") != config: raise ValueError(f"dataset configuration/source changed for {path.parent}; use a new output folder")
    return set(state.get("completed_chunks",[]))
def write_state(path: Path, config: dict, completed_chunks: set[int]) -> None:
    path.parent.mkdir(parents=True,exist_ok=True); temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"config":config,"completed_chunks":sorted(completed_chunks)},indent=2),encoding="utf-8"); os.replace(temporary,path)
def feature_example(image: np.ndarray,label: int,context: CompanyContext,window_end: pd.Timestamp)->bytes:
    return tf.train.Example(features=tf.train.Features(feature={"gaf":bytes_feature(tf.io.serialize_tensor(image.astype(np.float16)).numpy()),"label":ints_feature([label]),"symbol_id":ints_feature([context.symbol_id]),"exchange_id":ints_feature([context.exchange_id]),"sector_id":ints_feature([context.sector_id]),"industry_id":ints_feature([context.industry_id]),"subindustry_id":ints_feature([context.subindustry_id]),"asset_type_id":ints_feature([context.asset_type_id]),"market_cap_bucket":ints_feature([context.market_cap_bucket]),"index_ids":ints_feature(context.index_ids_on(window_end)),"window_end_unix":ints_feature([int(window_end.timestamp())])})).SerializeToString()
def build_timeframe(frame: pd.DataFrame,symbol: str,context: CompanyContext,timeframe: str,output: Path,window_size: int,horizon_bars: int,threshold: float,chunk_size: int=5000,max_rows: int=0)->dict:
    bars=resample_ohlcv(frame,timeframe); final_start=len(bars)-window_size-horizon_bars
    if final_start<0:return {"symbol":symbol,"timeframe":timeframe,"written":0,"skipped_chunks":0}
    total=final_start+1; config={"symbol":symbol.upper(),"timeframe":timeframe,"window_size":window_size,"horizon_bars":horizon_bars,"threshold":threshold,"chunk_size":chunk_size,"max_rows":max_rows,"source_rows":len(bars),"source_last_timestamp":str(bars["timestamp"].iloc[-1])}; manifest=state_path(output,timeframe,symbol); completed=read_state(manifest,config)
    ohlcv=bars[["open","high","low","close","volume"]].to_numpy(dtype=np.float32); closes=bars["close"].to_numpy(dtype=np.float64); timestamps=pd.to_datetime(bars["timestamp"]); seen:set[bytes]=set()
    for chunk in completed:
        for start in range(chunk*chunk_size,min((chunk+1)*chunk_size,total)):seen.add(raw_window_hash(ohlcv[start:start+window_size]))
    written=skipped_chunks=duplicates=purged=0
    for chunk in range((total+chunk_size-1)//chunk_size):
        if chunk in completed: skipped_chunks+=1; continue
        lower,upper=chunk*chunk_size,min((chunk+1)*chunk_size,total); root=manifest.parent; writers={}
        try:
            for start in range(lower,upper):
                end=start+window_size; digest=raw_window_hash(ohlcv[start:end])
                if digest in seen: duplicates+=1; continue
                seen.add(digest)
                # Purged split: DROP windows whose input bars or label bar cross a
                # split boundary, plus an embargo either side. A plain ratio cut put
                # near-identical stride-1 windows on both sides and labelled the last
                # windows of each split from the next split's bars.
                split=purged_split(start,total,window_size,horizon_bars)
                if split is None: purged+=1; continue
                if split not in writers:
                    destination=root/f"split={split}"/f"chunk-{chunk:05d}.tfrecord.gz"; destination.parent.mkdir(parents=True,exist_ok=True); writers[split]=(destination,tf.io.TFRecordWriter(str(destination.with_suffix(destination.suffix+".partial")),options="GZIP"))
                writers[split][1].write(feature_example(gaf_channels(closes[start:end]),direction_label(closes[end-1],closes[end-1+horizon_bars],threshold),context,timestamps.iloc[end-1])); written+=1
        finally:
            for destination,writer in writers.values(): writer.close(); partial=destination.with_suffix(destination.suffix+".partial"); partial.exists() and os.replace(partial,destination)
        completed.add(chunk); write_state(manifest,config,completed)
    return {"symbol":symbol,"timeframe":timeframe,"written":written,"duplicates":duplicates,"purged":purged,"skipped_chunks":skipped_chunks}
def main()->None:
    parser=argparse.ArgumentParser(); parser.add_argument("--tables",required=True); parser.add_argument("--timeframes",default="3m,5m,15m,45m,1h,1d"); parser.add_argument("--output",type=Path,default=Path("artifacts/tfrecords-contextual")); parser.add_argument("--window-size",type=int,default=60); parser.add_argument("--horizon-bars",type=int,default=1); parser.add_argument("--threshold",type=float,default=.001); parser.add_argument("--chunk-size",type=int,default=5000); parser.add_argument("--max-rows",type=int,default=0,help="Keep only the latest N valid source OHLCV rows; zero keeps all rows."); args=parser.parse_args()
    if args.max_rows<0: raise SystemExit("--max-rows must be zero or a positive integer")
    for symbol in [x.strip() for x in args.tables.split(",") if x.strip()]:
        try:
            frame,context=load_ohlcv(symbol),load_company_context(symbol)
            if args.max_rows: frame=frame.tail(args.max_rows).reset_index(drop=True)
        except (ValueError,mysql.connector.Error) as error: print({"symbol":symbol.upper(),"status":"skipped","reason":str(error)}); continue
        for timeframe in [x.strip() for x in args.timeframes.split(",") if x.strip()]: print(build_timeframe(frame,symbol,context,timeframe,args.output,args.window_size,args.horizon_bars,args.threshold,args.chunk_size,args.max_rows))
if __name__=="__main__": main()
