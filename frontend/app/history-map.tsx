"use client";
import { useEffect, useState } from "react";
import { formatClock, formatOffset, VenueEvent, VENUES } from "@/lib/contracts";

type Feature = {properties:{zone_id:number;name:string};geometry:{type:string;coordinates:number[][][][]}};
type Bucket = {time_bin:string;mins_since_end:number;counts:Record<string,number|null>};
type History = {events:Record<string,{venue_zone_id:number;buckets:Bucket[]}>};
type VenueConfig = Record<string,{zones:number[];coordinates:number[]}>;
const color = (count:number|null, max:number) => count === null ? '#dce2e4' : `hsl(${120-120*count/Math.max(1,max)} 65% 48%)`;

export default function HistoryMap({event}:{event:VenueEvent}) {
  const [data,setData] = useState<{features:Feature[];history:History;venues:VenueConfig}|null>(null);
  const [error,setError] = useState('');
  const [attempt,setAttempt] = useState(0);
  const [index,setIndex] = useState(0);
  const [selected,setSelected] = useState<number|null>(null);
  useEffect(()=>{
    let active=true; setError('');
    Promise.all(['/maps/taxi-zones.geojson','/maps/history.json','/maps/venues.json'].map(async path=>{
      const response=await fetch(path); if(!response.ok) throw new Error('Historical map data could not be loaded.'); return response.json();
    })).then(([geo,history,venues])=>{if(active)setData({features:geo.features,history,venues});}).catch(err=>{if(active)setError(err.message);});
    return ()=>{active=false;};
  },[attempt]);
  useEffect(()=>{setIndex(0);setSelected(null);},[event.event_id]);
  if(error) return <section className="history-map"><p role="alert">{error}</p><button onClick={()=>setAttempt(a=>a+1)}>Retry map</button></section>;
  if(!data) return <section className="history-map" role="status">Loading historical map…</section>;
  const cfg=data.venues[String(event.venue_zone_id)];
  const features=data.features.filter(f=>cfg.zones.includes(f.properties.zone_id));
  const buckets=data.history.events[event.event_id]?.buckets ?? [];
  const current=buckets[Math.min(index,Math.max(0,buckets.length-1))];
  const values=buckets.flatMap(b=>Object.values(b.counts)).filter((n):n is number=>n!==null);
  // Fixed across this event's full window so identical colors mean identical counts.
  const max=Math.max(1,...values);
  const points=features.flatMap(f=>f.geometry.coordinates.flat(2)).concat([cfg.coordinates]);
  const lonMin=Math.min(...points.map(p=>p[0])),lonMax=Math.max(...points.map(p=>p[0]));
  const latMin=Math.min(...points.map(p=>p[1])),latMax=Math.max(...points.map(p=>p[1]));
  const lonScale=Math.cos((latMax+latMin)/2*Math.PI/180);
  const scale=Math.min(620/((lonMax-lonMin)*lonScale),320/(latMax-latMin));
  const project=(p:number[])=>[340+(p[0]-(lonMin+lonMax)/2)*lonScale*scale,180-(p[1]-(latMin+latMax)/2)*scale];
  const path=(f:Feature)=>f.geometry.coordinates.map(poly=>poly.map(ring=>ring.map((p,i)=>`${i?'L':'M'}${project(p).join(',')}`).join(' ')+' Z').join(' ')).join(' ');
  const count=(id:number)=>current?.counts[String(id)] ?? null;
  const star=project(cfg.coordinates);
  const hasCounts=features.some(f=>count(f.properties.zone_id)!==null);
  return <section className="history-map" aria-label="Historical pickups by taxi zone">
    <div className="section-label"><span>HISTORICAL PICKUPS BY ZONE</span><span>★ {VENUES[event.venue_zone_id].name}</span></div>
    <p>Recorded pickups · unweighted · New York local time</p>
    {!hasCounts && <p className="notice-box notice-warning" role="status">Zone counts are unavailable for this interval. Gray means missing data, not zero pickups.</p>}
    <svg viewBox="0 0 680 360" aria-label="Taxi zone boundaries with venue location" className="history-svg">
      {features.map(f=><path key={f.properties.zone_id} d={path(f)} fillRule="evenodd" fill={color(count(f.properties.zone_id),max)} stroke={selected===f.properties.zone_id?'#18221d':'white'} strokeWidth={selected===f.properties.zone_id?3:1.5} tabIndex={0} role="button" aria-label={`${f.properties.name}, zone ${f.properties.zone_id}: ${count(f.properties.zone_id) ?? 'unavailable'} pickups`} onMouseEnter={()=>setSelected(f.properties.zone_id)} onFocus={()=>setSelected(f.properties.zone_id)} onClick={()=>setSelected(f.properties.zone_id)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setSelected(f.properties.zone_id);}}}><title>{f.properties.name}: {count(f.properties.zone_id) ?? 'No data'} pickups</title></path>)}
      <text x={star[0]} y={star[1]} textAnchor="middle" dominantBaseline="central" fontSize="28" fill="#172b46" stroke="white" strokeWidth="1" paintOrder="stroke" pointerEvents="none">★</text>
      <text x="650" y="28" fill="#667268" fontSize="12">N ↑</text>
    </svg>
    <div className="map-legend">{values.length > 0 && <><span style={{background:color(0,max)}}/>0 <i/> <span style={{background:color(max/2,max)}}/>{Math.round(max/2)} <i/> <span style={{background:color(max,max)}}/>{max} pickups <i/></>} <span style={{background:'#dce2e4'}}/>No data</div>
    <label className="map-slider">{current ? `${formatOffset(current.mins_since_end)} · ${formatClock(current.time_bin)} (15-minute interval)` : 'No event window available'}<input aria-label="Historical map time interval" type="range" min="0" max={Math.max(0,buckets.length-1)} value={Math.min(index,Math.max(0,buckets.length-1))} disabled={!buckets.length} onChange={e=>setIndex(Number(e.target.value))}/></label>
    <div className="table-scroll"><table><thead><tr><th>ZONE</th><th>ROLE</th><th>PICKUPS</th></tr></thead><tbody>{features.map(f=><tr key={f.properties.zone_id} style={{background:selected===f.properties.zone_id?'#f0f5e8':undefined}}><td>{f.properties.zone_id} · {f.properties.name}</td><td>{f.properties.zone_id===event.venue_zone_id?'Core':'Spillover'}</td><td>{count(f.properties.zone_id) ?? 'Unavailable'}</td></tr>)}</tbody></table></div>
    <p className="perf-caption">Colors use a fixed scale across this event. Counts use pickup time; the demand curve uses weighted request-time counts, so their totals may differ. Boundaries: NYC Open Data, Taxi Zones.</p>
  </section>;
}
