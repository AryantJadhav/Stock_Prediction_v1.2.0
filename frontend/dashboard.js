const { createElement: h, useEffect, useRef, useState } = React;
const SYMBOLS = ['RELIANCE', 'TCS', 'INFY', 'HDFCBANK']; const NAMES = {RELIANCE:'Reliance Industries', TCS:'Tata Consultancy Services', INFY:'Infosys', HDFCBANK:'HDFC Bank'};
const price = value => value == null ? '-' : 'INR ' + value.toLocaleString('en-IN', {minimumFractionDigits: 2, maximumFractionDigits: 2});
/* Tell the backend to drop the session before clearing it locally, so the token
   is invalidated server-side rather than merely forgotten by this window. The
   redirect happens either way -- a failed logout call must not strand the user
   in a session they asked to end. */
const signOut = () => { const token = sessionStorage.getItem('authToken'); fetch('/api/auth/logout', {method:'POST', headers:{Authorization:'Bearer ' + token}}).catch(() => {}).finally(() => { sessionStorage.removeItem('authToken'); sessionStorage.removeItem('authUser'); location.replace('login.html'); }); };
const change = quote => quote ? ((quote.close - quote.previousClose) / quote.previousClose) * 100 : 0;
const tone = value => value >= 0 ? 'up' : 'down';
function App() {
  /* Which section is showing. Everything lives in this one page: switching is a
     state change, never a navigation, so the price WebSocket, the chart and any
     running download all survive a tab switch. Seeded from the URL hash so a
     reload or a bookmark returns to the same section without a page load. */
  const [view, setView] = useState(() => {
    const fromHash = (location.hash || '').replace('#', '');
    return ['dashboard', 'watchlist', 'holdings', 'positions'].includes(fromHash) ? fromHash : 'dashboard';
  });
  useEffect(() => { location.hash = view; }, [view]);
  const [portfolio, setPortfolio] = useState({holdings:null, positions:null, error:null, loading:false});
  /* The tradable universe. Seeded with the four demo symbols so the page renders
     before the request returns, then replaced with the real list from the
     company table -- all 519, not a hard-coded handful. */
  const [universe, setUniverse] = useState(() => SYMBOLS.map(symbol => ({symbol, company_name: NAMES[symbol]})));
  useEffect(() => {
    const token = sessionStorage.getItem('authToken');
    if (!token) return;
    fetch('/api/companies', {headers:{Authorization:'Bearer ' + token}})
      .then(response => response.ok ? response.json() : null)
      .then(body => { if (body && body.companies && body.companies.length) setUniverse(body.companies); })
      .catch(() => {});   // keep the seeded list; the watchlist still works
  }, []);
  const namesMap = React.useMemo(() => Object.fromEntries(universe.map(row => [row.symbol, row.company_name || row.symbol])), [universe]);
  const [selected, setSelected] = useState('RELIANCE'); const [brokerStatus, setBrokerStatus] = useState({}); const [ingest, setIngest] = useState({running:false, completedSymbols:0, totalSymbols:0, inserted:0, failedSymbols:0, failures:[]}); const [discovery, setDiscovery] = useState({running:false, lines:[]}); const [macro, setMacro] = useState({running:false, completedInstruments:0, totalInstruments:0, inserted:0, failed:0, failures:[]}); const [search, setSearch] = useState(''); const [quotes, setQuotes] = useState({}); const [candles, setCandles] = useState({}); const [status, setStatus] = useState('Connecting');
  const chartRef = useRef(null); const seriesRef = useRef(null); const chartHost = useRef(null);
  /* Timestamp of the last button press. The POST that starts the run and the
     first GET of /progress are in flight at the same time, so the GET can be
     answered first and return the PREVIOUS run's finished state -- which would
     re-enable the button and make the click look ignored. While a start is
     pending we ignore any "not running" reading. The 15s cap stops a run that
     fails instantly from leaving the UI stuck on "starting" forever. */
  const startingRef = useRef(0);
  const macroStartRef = useRef(0);
  useEffect(() => { const socket = new WebSocket('ws://localhost:8081/ws/prices'); const apply = tick => { setQuotes(old => ({...old, [tick.symbol]: tick})); setCandles(old => ({...old, [tick.symbol]: [...(old[tick.symbol] || []), tick].slice(-200)})); }; socket.onopen = () => setStatus('Live demo feed'); socket.onclose = () => setStatus('Feed unavailable'); socket.onerror = () => setStatus('Feed unavailable'); socket.onmessage = event => { const message = JSON.parse(event.data); if (message.type === 'snapshot') message.data.forEach(apply); if (message.type === 'tick' || !message.type) apply(message); }; return () => socket.close(); }, []);
  /* Broker session state, refreshed every minute so the "time left today"
     reading does not go stale while the dashboard sits open. sharekhan.html has
     already restored any saved session by the time we get here, so this only
     reads status rather than reconnecting. */
  useEffect(() => { const token = sessionStorage.getItem('authToken'); if (!token) return; const read = () => fetch('/api/sharekhan/session', {headers:{Authorization:'Bearer ' + token}}).then(response => response.ok ? response.json() : null).then(status => { if (status) setBrokerStatus(status); }).catch(() => {}); read(); const timer = setInterval(read, 60000); return () => clearInterval(timer); }, []);
  useEffect(() => { fetch('/api/history/' + selected + '?interval=1m&limit=120').then(response => { if (!response.ok) throw new Error('Historical data request failed'); return response.json(); }).then(result => { setCandles(old => ({...old, [selected]: result.candles})); }).catch(() => {}); }, [selected]);
  useEffect(() => { const chart = LightweightCharts.createChart(chartHost.current, {height: 450, layout: {background: {color: '#111b31'}, textColor: '#8394b9'}, grid: {vertLines:{color:'#1d2b49'},horzLines:{color:'#1d2b49'}}, rightPriceScale:{borderColor:'#293b60'},timeScale:{borderColor:'#293b60',timeVisible:true,secondsVisible:true}}); const series = chart.addCandlestickSeries({upColor:'#2dd4a8',downColor:'#fb7185',borderVisible:false,wickUpColor:'#2dd4a8',wickDownColor:'#fb7185'}); chartRef.current = chart; seriesRef.current = series; const resize = () => chart.applyOptions({width: chartHost.current.clientWidth}); resize(); window.addEventListener('resize', resize); return () => { window.removeEventListener('resize', resize); chart.remove(); }; }, []);
  useEffect(() => { if (seriesRef.current && candles[selected]) seriesRef.current.setData(candles[selected]); }, [candles, selected]);
  /* Poll ingestion progress while a run is active. Polling only when running
     keeps an idle dashboard from making a request every two seconds forever. */
  useEffect(() => { const token = sessionStorage.getItem('authToken'); if (!token) return; const read = () => fetch('/api/ingest/progress', {headers:{Authorization:'Bearer ' + token}}).then(response => response.ok ? response.json() : null).then(state => { if (!state) return; if (!state.running && startingRef.current && Date.now() - startingRef.current < 15000) return; if (state.running) startingRef.current = 0; setIngest(state); }).catch(() => {}); read(); if (!ingest.running) return; const timer = setInterval(read, 2000); return () => clearInterval(timer); }, [ingest.running]);
  const startIngest = () => { const token = sessionStorage.getItem('authToken'); startingRef.current = Date.now(); setIngest(old => ({...old, running:true, phase:'Starting…', completedSymbols:0, totalSymbols:0, inserted:0, failedSymbols:0, failures:[], error:null})); fetch('/api/ingest/historical?interval=auto', {method:'POST', headers:{Authorization:'Bearer ' + token}}).then(response => { if (!response.ok) return response.json().then(body => { throw new Error(body.message || 'Could not start the download'); }); }).catch(error => { startingRef.current = 0; setIngest(old => ({...old, running:false, failures:[String(error.message || error)]})); }); };
  /* Macro progress polling, mirroring the equity poller. */
  useEffect(() => { const token = sessionStorage.getItem('authToken'); if (!token) return; const read = () => fetch('/api/macro/progress', {headers:{Authorization:'Bearer ' + token}}).then(response => response.ok ? response.json() : null).then(state => { if (!state) return; if (!state.running && macroStartRef.current && Date.now() - macroStartRef.current < 15000) return; if (state.running) macroStartRef.current = 0; setMacro(state); }).catch(() => {}); read(); if (!macro.running) return; const timer = setInterval(read, 2000); return () => clearInterval(timer); }, [macro.running]);
  /* One-press instrument discovery. Writes the full report to
     backend/data/discovery-report.json and shows only a summary -- the master
     lists run to thousands of instruments and belong in a file, not a panel. */
  const runDiscovery = () => { const token = sessionStorage.getItem('authToken'); setDiscovery({running:true, lines:['Reading instrument masters for NC, BC, RN, NF, MX…']}); fetch('/api/discovery/report', {method:'POST', headers:{Authorization:'Bearer ' + token}}).then(response => response.ok ? response.json() : response.text().then(text => { /* Show what the server actually said. A generic "failed" hides the one detail that matters, and an error page is often HTML rather than JSON. */ let detail = text; try { const body = JSON.parse(text); detail = body.message || body.error || text; } catch (ignored) { } throw new Error('HTTP ' + response.status + ' — ' + String(detail).slice(0, 400)); })).then(body => setDiscovery({running:false, lines:body.summary, writtenTo:body.writtenTo})).catch(error => setDiscovery({running:false, lines:[], error:String(error.message || error)})); };
  /* Commodity / currency / index download. Same start-race handling as the
     equity one: publish optimistically, ignore stale "not running" readings. */
  const startMacro = () => { const token = sessionStorage.getItem('authToken'); macroStartRef.current = Date.now(); setMacro({running:true, phase:'Starting…', completedInstruments:0, totalInstruments:0, inserted:0, failed:0, failures:[], error:null}); fetch('/api/macro/download', {method:'POST', headers:{Authorization:'Bearer ' + token}}).then(response => { if (!response.ok) return response.text().then(text => { let detail = text; try { const body = JSON.parse(text); detail = body.message || body.error || text; } catch (ignored) { } throw new Error('HTTP ' + response.status + ' — ' + String(detail).slice(0, 300)); }); }).catch(error => { macroStartRef.current = 0; setMacro(old => ({...old, running:false, error:String(error.message || error)})); }); };
  /* Holdings and positions are fetched when their tab is first opened rather
     than on load: they hit the broker API, and paying that cost for a tab the
     user may never visit is waste. Refetched on tab entry so the numbers are
     current, since positions move during market hours. */
  useEffect(() => {
    if (view !== 'holdings' && view !== 'positions') return;
    const token = sessionStorage.getItem('authToken');
    if (!token) return;

    /* Only the FIRST load shows a spinner. Later refreshes replace the numbers
       in place -- flashing "Loading…" over a table every few seconds makes it
       unreadable and hides the values the user is watching. */
    let first = true;
    const read = () => {
      if (first) setPortfolio(old => ({...old, loading:true, error:null}));
      fetch('/api/portfolio/' + view, {headers:{Authorization:'Bearer ' + token}})
        .then(response => response.ok ? response.json() : response.text().then(text => { let detail = text; try { const body = JSON.parse(text); detail = body.message || body.error || text; } catch (ignored) { } throw new Error('HTTP ' + response.status + ' — ' + String(detail).slice(0, 300)); }))
        .then(body => setPortfolio(old => ({...old, loading:false, [view]: body.rows || [], error:null, updatedAt:new Date()})))
        .catch(error => setPortfolio(old => ({...old, loading:false, error:String(error.message || error)})))
        .finally(() => { first = false; });
    };
    read();

    /* Positions move tick by tick during the session; holdings change only on
       settlement, so polling them hard would burn broker rate limit for data
       that is the same every time. Polling stops when the tab is left, and
       pauses when the window is hidden -- a background tab refreshing every
       15s for hours is pure waste. */
    const everyMs = view === 'positions' ? 15000 : 60000;
    const timer = setInterval(() => { if (!document.hidden) read(); }, everyMs);
    const onVisible = () => { if (!document.hidden) read(); };
    document.addEventListener('visibilitychange', onVisible);
    return () => { clearInterval(timer); document.removeEventListener('visibilitychange', onVisible); };
  }, [view]);
  const current = quotes[selected]; const currentChange = change(current); const query = search.trim().toLowerCase();
  /* Capped in the dashboard's narrow side panel -- rendering 519 rows there is
     unusable and slow. The Watchlist tab shows the full filtered list. */
  const matching = universe.filter(row => (`${row.symbol} ${row.company_name || ''}`).toLowerCase().includes(query)).map(row => row.symbol);
  const filteredSymbols = view === 'watchlist' ? matching : matching.slice(0, 60);
  return h('main', {className:'terminal'}, h('header', null, h('div', null, h('h1', null, 'StockPulse'), h('p', null, 'Market intelligence workspace')), h('div', {className:'feed-status'}, h('i', {className: status === 'Live demo feed' ? 'live' : ''}), status), h('div', {className:'user'}, (sessionStorage.getItem('authUser') || 'A').charAt(0).toUpperCase(), h('span', null, sessionStorage.getItem('authUser') || 'Analyst'), h('button', {className:'signout', onClick:signOut, title:'Sign out'}, 'Sign out'))),
/* Section tabs. Plain buttons that swap state -- no links, no page loads, so
   nothing here can open a new window or tear down the live price feed. */
h('nav', {className:'tabs'}, [['dashboard','Dashboard'],['watchlist','Watchlist'],['holdings','Holdings'],['positions','Positions']].map(([key, label]) => h('button', {key, className: view === key ? 'tab active' : 'tab', onClick:() => setView(key), 'aria-current': view === key ? 'page' : undefined}, label))),
h('section', {className:'indices'}, h(Index, {name:'NIFTY 50', value:'24,671.35', move:0.42}), h(Index, {name:'SENSEX', value:'80,449.61', move:0.36}), h(Index, {name:'WATCHLIST', value:`${Object.keys(quotes).length} / 4`, note:'symbols streaming'}), h(Index, {name:'MARKET STATUS', value:status === 'Live demo feed' ? 'Open' : 'Offline', note:'Demo data only'})), view === 'watchlist' ? h(WatchlistView, {quotes, selected, setSelected, search, setSearch, filteredSymbols, namesMap}) :
view === 'holdings' ? h(PortfolioView, {title:'Holdings', subtitle:'Refreshes every minute', rows:portfolio.holdings, loading:portfolio.loading, error:portfolio.error, broker:brokerStatus, updatedAt:portfolio.updatedAt}) :
view === 'positions' ? h(PortfolioView, {title:'Positions', subtitle:'Refreshes every 15 seconds', rows:portfolio.positions, loading:portfolio.loading, error:portfolio.error, broker:brokerStatus, updatedAt:portfolio.updatedAt}) :
h('section', {className:'workspace'}, h('aside', {className:'watchlist panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Watchlist'), h('small', null, 'NSE equities')), h('button', {type:'button', 'aria-label':'Add symbol'}, '+')), h('label', {className:'search-box'}, h('span', null, 'Search'), h('input', {type:'search', value:search, onChange:event => setSearch(event.target.value), placeholder:'Search symbol or name', 'aria-label':'Search watchlist'})), filteredSymbols.map(symbol => h('button', {key:symbol, className:`ticker ${selected === symbol ? 'selected' : ''}`, onClick:() => setSelected(symbol)}, h('span', null, h('b', null, symbol), h('small', null, namesMap[symbol])), h('span', {className:'right'}, h('b', null, price(quotes[symbol]?.close)), h('small', {className:tone(change(quotes[symbol]))}, quotes[symbol] ? `${change(quotes[symbol]) >= 0 ? '+' : ''}${change(quotes[symbol]).toFixed(2)}%` : 'Waiting'))))), h('section', {className:'panel chart-panel'}, h('div', {className:'instrument'}, h('div', null, h('h2', null, selected), h('small', null, 'NSE - Live candles')), h('div', {className:'current-price'}, h('b', null, price(current?.close)), h('small', {className:tone(currentChange)}, `${currentChange >= 0 ? '+' : ''}${currentChange.toFixed(2)}% today`))), h('nav', null, ['1s','1m','5m','1D'].map(item => h('button', {key:item, className:item === '1s' ? 'active' : ''}, item)), h('span', null), h('button', null, 'Candles'), h('button', null, 'Indicators')), h('div', {ref:chartHost, className:'chart'}), h('div', {className:'metrics'}, h(Metric,{name:'Open',value:price(current?.open)}), h(Metric,{name:'Day high',value:price(current?.high)}), h(Metric,{name:'Day low',value:price(current?.low)}), h(Metric,{name:'Previous close',value:price(current?.previousClose)}))), h('aside', {className:'side'}, h('section', {className:'panel insight'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Insights'), h('small', null, 'Demo insights'))), h('div', {className:'sentiment'}, h('b', {className:tone(currentChange)}, currentChange >= 0 ? 'Bullish' : 'Cautious'), h('p', null, 'Live price movement is available. Prediction signals will appear here when the model is connected.')), h('div', {className:'notice'}, 'Prediction engine is not connected')), h('section', {className:'panel news-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'News & Events'), h('small', null, 'Market updates'))), h('article', {className:'news-item'}, h('span', {className:'news-tag blue'}, 'MARKET'), h('b', null, 'NSE market session is currently open'), h('small', null, 'Live demo feed  Just now')), h('article', {className:'news-item'}, h('span', {className:'news-tag purple'}, 'EARNINGS'), h('b', null, 'Track quarterly results and corporate actions'), h('small', null, 'Events calendar  Coming soon')), h('article', {className:'news-item'}, h('span', {className:'news-tag amber'}, 'ALERT'), h('b', null, 'Set price alerts for your watchlist'), h('small', null, 'Notifications  Coming soon'))),  /* Broker connection lives on sharekhan.html, which every sign-in passes through
   before reaching this dashboard. Duplicating the form here meant two places to
   keep in step, and a second path that could set credentials without saving them
   to the user's account. This panel shows connection state only. */
h('section', {className:'panel connection-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Broker session'), h('small', null, 'Sharekhan'))), h('p', {className:brokerStatus.expiredLikely ? 'connection-error' : brokerStatus.present ? 'connection-success' : 'connection-error'}, brokerStatus.detail || 'Checking…'), h('button', {className:'connect-token', onClick:() => location.href = 'sharekhan.html'}, brokerStatus.present && !brokerStatus.expiredLikely ? 'Manage connection' : 'Connect broker')),
/* Historical download. Disabled without a live broker session, since every
   request would otherwise fail on auth 519 times in a row. */
h('section', {className:'panel connection-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Historical data'), h('small', null, 'Stocks, then macro'))), h('p', {className:'ingest-note'}, ingest.running ? (ingest.totalSymbols ? `${ingest.completedSymbols} / ${ingest.totalSymbols} symbols · ${ingest.inserted.toLocaleString('en-IN')} bars added${ingest.currentSymbol ? ' · ' + ingest.currentSymbol : ''}` : (ingest.phase || 'Starting…')) : ingest.completedSymbols ? `Last run: ${ingest.inserted.toLocaleString('en-IN')} bars added, ${ingest.failedSymbols} failed` : 'Downloads all 519 stocks, then oil, gold, the rupee and every index. Sharekhan keeps about 10 trading days of minute data, so run this daily to build history.'), ingest.running ? h('div', {className:'ingest-bar'}, h('i', {style:{width:(ingest.totalSymbols ? Math.round(ingest.completedSymbols / ingest.totalSymbols * 100) : 0) + '%'}})) : null, h('button', {className:'connect-token', onClick:startIngest, disabled:ingest.running || !brokerStatus.present || brokerStatus.expiredLikely}, ingest.running ? 'Downloading…' : 'Download historical data'), ingest.error ? h('p', {className:'connection-error'}, ingest.error) : (ingest.failures && ingest.failures.length ? h('p', {className:'connection-error'}, ingest.failures[0]) : null)),/* Commodities, currencies and indices. Futures contracts are re-resolved to the
   near month on every run, so this stays correct across expiries. */
h('section', {className:'panel connection-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Macro data'), h('small', null, 'Oil · Gold · Rupee · Indices'))), h('p', {className:'ingest-note'}, macro.running ? (macro.totalInstruments ? `${macro.completedInstruments} / ${macro.totalInstruments} · ${(macro.inserted||0).toLocaleString('en-IN')} bars${macro.currentInstrument ? ' · ' + macro.currentInstrument : ''}` : (macro.phase || 'Starting…')) : macro.completedInstruments ? `Last run: ${(macro.inserted||0).toLocaleString('en-IN')} bars added, ${macro.failed} failed` : 'Crude oil, gold, silver, gas, four currency pairs and every NSE/BSE index.'), macro.running ? h('div', {className:'ingest-bar'}, h('i', {style:{width:(macro.totalInstruments ? Math.round(macro.completedInstruments / macro.totalInstruments * 100) : 0) + '%'}})) : null, h('button', {className:'connect-token', onClick:startMacro, disabled:macro.running || !brokerStatus.present || brokerStatus.expiredLikely}, macro.running ? 'Downloading…' : 'Download macro data'), macro.error ? h('p', {className:'connection-error'}, macro.error) : (macro.failures && macro.failures.length ? h('p', {className:'connection-error'}, macro.failures[0]) : null)),
/* Instrument discovery: finds which Sharekhan segment carries commodities,
   currencies and indices, and what their scrip codes are. */
h('section', {className:'panel connection-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Instruments'), h('small', null, 'Commodities · Currency · Indices'))), h('p', {className:'ingest-note'}, discovery.running ? 'Reading instrument masters…' : (discovery.lines && discovery.lines.length ? discovery.lines.join(' · ') : 'Find crude oil, gold, USDINR and the indices across NSE, BSE, MCX.')), discovery.writtenTo ? h('p', {className:'connection-success'}, 'Report saved to ' + discovery.writtenTo) : null, h('button', {className:'connect-token', onClick:runDiscovery, disabled:discovery.running || !brokerStatus.present || brokerStatus.expiredLikely}, discovery.running ? 'Scanning…' : 'Discover instruments'), discovery.error ? h('p', {className:'connection-error'}, discovery.error) : null),
h('section', {className:'panel activity'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Activity'), h('small', null, 'This session'))), h('p', null, '  WebSocket price feed active'), h('p', null, '  Prediction integration pending')))));
}
/* Full watchlist view: same data as the dashboard's side panel, with room for
   the columns that panel has no space for. */
function WatchlistView({quotes, selected, setSelected, search, setSearch, filteredSymbols, namesMap}) {
  return h('section', {className:'panel table-panel'},
    h('div', {className:'heading'}, h('div', null, h('h2', null, 'Watchlist'), h('small', null, 'NSE equities'))),
    h('label', {className:'search-box'}, h('span', null, 'Search'), h('input', {type:'search', value:search, onChange:event => setSearch(event.target.value), placeholder:'Search symbol or name', 'aria-label':'Search watchlist'})),
    filteredSymbols.length === 0 ? h('p', {className:'empty-search'}, 'No symbols match that search.') :
    h('table', {className:'grid'},
      h('thead', null, h('tr', null, ['Symbol','Company','Last','Change','Open','High','Low'].map(label => h('th', {key:label, className: label === 'Symbol' || label === 'Company' ? '' : 'num'}, label)))),
      h('tbody', null, filteredSymbols.map(symbol => { const quote = quotes[symbol]; const move = change(quote); return h('tr', {key:symbol, className: selected === symbol ? 'selected' : '', onClick:() => setSelected(symbol)},
        h('td', null, h('b', null, symbol)),
        h('td', null, h('small', null, namesMap[symbol] || '')),
        h('td', {className:'num'}, price(quote?.close)),
        h('td', {className:'num ' + tone(move)}, quote ? `${move >= 0 ? '+' : ''}${move.toFixed(2)}%` : '-'),
        h('td', {className:'num'}, price(quote?.open)),
        h('td', {className:'num'}, price(quote?.high)),
        h('td', {className:'num'}, price(quote?.low))); }))));
}

/* Holdings and Positions share a shape -- a broker-supplied list of rows -- so
   they share a component. Columns are derived from the data rather than
   hard-coded, because the exact field names Sharekhan returns are not yet
   confirmed and inventing them would render an empty table over real data. */
function PortfolioView({title, subtitle, rows, loading, error, broker, updatedAt}) {
  const stamp = updatedAt ? updatedAt.toLocaleTimeString('en-IN', {hour:'2-digit', minute:'2-digit', second:'2-digit'}) : null;
  if (!broker || !broker.present || broker.expiredLikely) {
    return h('section', {className:'panel table-panel'},
      h('div', {className:'heading'}, h('div', null, h('h2', null, title), h('small', null, subtitle))),
      h('p', {className:'empty-search'}, 'Connect your Sharekhan session to see live ' + title.toLowerCase() + '.'),
      h('button', {className:'connect-token', onClick:() => location.href = 'sharekhan.html'}, 'Connect broker'));
  }
  if (loading) return h('section', {className:'panel table-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, title), h('small', null, subtitle))), h('p', {className:'empty-search'}, 'Loading…'));
  if (error) return h('section', {className:'panel table-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, title), h('small', null, subtitle))), h('p', {className:'connection-error'}, error));
  if (!rows || rows.length === 0) return h('section', {className:'panel table-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, title), h('small', null, subtitle))), h('p', {className:'empty-search'}, 'No ' + title.toLowerCase() + ' to show.'));

  const columns = Object.keys(rows[0]);
  const pretty = key => key.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/_/g, ' ').replace(/^./, c => c.toUpperCase());
  return h('section', {className:'panel table-panel'},
    h('div', {className:'heading'}, h('div', null, h('h2', null, title), h('small', null, `${rows.length} ${rows.length === 1 ? 'row' : 'rows'} · ${subtitle}`)), stamp ? h('small', {className:'live-stamp'}, 'Updated ' + stamp) : null),
    h('div', {className:'table-scroll'}, h('table', {className:'grid'},
      h('thead', null, h('tr', null, columns.map(key => h('th', {key, className: typeof rows[0][key] === 'number' ? 'num' : ''}, pretty(key))))),
      h('tbody', null, rows.map((row, index) => h('tr', {key:index}, columns.map(key => h('td', {key, className: typeof row[key] === 'number' ? 'num' : ''}, row[key] == null ? '-' : String(row[key])))))))));
}

function Index({name,value,move,note}) { return h('article', null, h('small', null, name), h('b', null, value), h('em', {className: move == null ? '' : tone(move)}, move == null ? note : `+${move.toFixed(2)}%`)); }
function Metric({name,value}) { return h('article', null, h('small', null, name), h('b', null, value)); }
const css = `*{box-sizing:border-box}body{margin:0;background:#09111f;color:#edf3ff;font-family:Inter,system-ui,sans-serif}.terminal{max-width:1580px;margin:auto;padding:25px}header{display:flex;align-items:center;gap:20px;margin-bottom:22px}h1,h2,p{margin:0}h1{font-size:24px;letter-spacing:-1px}header p,small{display:block;color:#8798bb;font-size:12px;margin-top:4px}.feed-status{margin-left:auto;color:#a7b7d6;font-size:12px}.feed-status i{display:inline-block;width:8px;height:8px;border-radius:50%;background:#f59e0b;margin-right:7px}.feed-status i.live{background:#2dd4a8;box-shadow:0 0 10px #2dd4a8}.user{display:flex;align-items:center;gap:8px}.user::first-letter{background:#304c81}.user span{font-size:13px}.signout{margin-left:10px;background:#1b2b4a;border:1px solid #314a76;border-radius:6px;color:#b7c7e5;font-size:11px;padding:5px 10px;cursor:pointer}.signout:hover{background:#25395f}.indices{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:18px}.indices article,.panel{background:#111b31;border:1px solid #223354;border-radius:13px}.indices article{padding:15px 17px}.indices b,.metrics b{display:block;font-size:17px;margin:5px 0}.indices em{font-size:12px;font-style:normal;color:#8495b9}.up{color:#2dd4a8!important}.down{color:#fb7185!important}.workspace{display:grid;grid-template-columns:245px minmax(460px,1fr) 255px;gap:18px}.panel{padding:16px}.heading{display:flex;justify-content:space-between}.heading h2{font-size:14px}.heading button{background:#1b2b4a;border:1px solid #314a76;border-radius:6px;color:#b7c7e5;font-size:18px;width:28px}.search-box{display:flex;align-items:center;gap:7px;background:#0c1529;border:1px solid #2a3d63;border-radius:8px;padding:8px 9px;margin:14px 0 7px;color:#8193b8}.search-box:focus-within{border-color:#5b84cf;box-shadow:0 0 0 2px #29497a}.search-box input{background:transparent;border:0;outline:0;color:#edf3ff;width:100%;font:inherit;font-size:12px}.search-box input::placeholder{color:#6f82a8}.empty-search{font-size:12px;color:#8394b9;text-align:center;padding:20px 5px}.ticker{border:0;border-radius:9px;background:transparent;color:#edf3ff;width:100%;padding:12px 9px;display:flex;justify-content:space-between;text-align:left;margin-top:8px;cursor:pointer}.ticker:hover,.ticker.selected{background:#1b2a49}.ticker b{font-size:13px;display:block}.right{text-align:right}.chart-panel{padding:19px}.instrument{display:flex;justify-content:space-between}.instrument h2{font-size:20px}.current-price{text-align:right}.current-price b{display:block;font-size:22px}.current-price small{font-size:12px}.chart-panel nav{display:flex;gap:6px;margin:18px 0 12px}.chart-panel nav span{flex:1}.chart-panel nav button{background:transparent;border:1px solid transparent;border-radius:6px;color:#8fa0c2;padding:6px 9px;font-size:12px}.chart-panel nav button.active{background:#2a4778;color:white}.chart-panel nav button:nth-last-child(-n+2){border-color:#2d416a}.chart{min-height:450px}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:14px}.metrics article{background:#0c1529;padding:12px;border-radius:9px}.metrics b{font-size:13px}.side{display:grid;align-content:start;gap:18px}.sentiment{margin:16px 0 12px;background:#0c1529;border-radius:9px;padding:13px}.sentiment p{font-size:12px;color:#90a1c1;line-height:1.5;margin-top:8px}.notice{background:#332919;border:1px solid #5a4729;color:#e6b45d;padding:9px;border-radius:7px;font-size:11px}.activity p{font-size:12px;color:#9daed0;margin-top:14px}.connection-panel{padding:15px}.save-credentials,.generate-token,.connect-token{width:100%;border:0;border-radius:7px;padding:9px;margin-top:13px;background:#2b4f8d;color:#f3f7ff;font-size:12px;cursor:pointer}.save-credentials{background:#234d72}.save-credentials:disabled{opacity:.45;cursor:not-allowed}.token-input{width:100%;margin-top:10px;padding:9px;border-radius:7px;border:1px solid #2a3d63;background:#0c1529;color:#edf3ff;outline:0}.token-input:focus{border-color:#5b84cf}.connect-token{background:#183b6b}.connect-token:disabled{opacity:.45;cursor:not-allowed}.ingest-note{font-size:11px;line-height:1.5;color:#8fa0c2;margin-top:10px}.ingest-bar{height:4px;border-radius:3px;background:#1a2745;margin-top:9px;overflow:hidden}.ingest-bar i{display:block;height:100%;background:#2dd4a8;transition:width .4s ease}.connection-success,.connection-error{font-size:11px;line-height:1.4;margin-top:10px}.connection-success{color:#2dd4a8}.connection-error{color:#fb7185}.tabs{display:flex;gap:6px;margin-bottom:18px;border-bottom:1px solid #223354}.tab{background:transparent;border:0;border-bottom:2px solid transparent;color:#8fa0c2;padding:9px 16px;font:inherit;font-size:13px;cursor:pointer;margin-bottom:-1px}.tab:hover{color:#cfdcf5}.tab.active{color:#edf3ff;border-bottom-color:#4a7fd0}.table-panel{padding:18px}.live-stamp{color:#2dd4a8;font-size:11px;white-space:nowrap}.table-scroll{overflow-x:auto;margin-top:14px}table.grid{width:100%;border-collapse:collapse;margin-top:12px;font-size:12px}table.grid th{text-align:left;color:#8798bb;font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.4px;padding:9px 12px;border-bottom:1px solid #223354;white-space:nowrap}table.grid td{padding:10px 12px;border-bottom:1px solid #18253f;white-space:nowrap}table.grid td.num,table.grid th.num{text-align:right}table.grid tbody tr{cursor:pointer}table.grid tbody tr:hover{background:#16233d}table.grid tbody tr.selected{background:#1b2a49}.news-panel{padding-bottom:10px}.news-item{border-top:1px solid #223354;padding:12px 0 2px;margin-top:11px}.news-item b{display:block;font-size:12px;line-height:1.4;margin:7px 0 4px}.news-item small{font-size:10px}.news-tag{display:inline-block;border-radius:4px;padding:3px 6px;font-size:9px;font-weight:700;letter-spacing:.5px}.news-tag.blue{background:#183b6b;color:#75b6ff}.news-tag.purple{background:#38255f;color:#c4a2ff}.news-tag.amber{background:#514021;color:#f2c568}@media(max-width:1120px){.workspace{grid-template-columns:225px 1fr}.side{display:none}}@media(max-width:700px){.terminal{padding:15px}.indices{grid-template-columns:repeat(2,1fr)}.workspace{grid-template-columns:1fr}.watchlist{order:2}.chart{min-height:360px}.metrics{grid-template-columns:repeat(2,1fr)}}`; document.head.insertAdjacentHTML('beforeend', `<style>${css}</style>`); ReactDOM.createRoot(document.getElementById('root')).render(h(App));







