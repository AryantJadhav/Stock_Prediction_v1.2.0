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
  const [feed, setFeed] = useState({});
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
  const [selected, setSelected] = useState('RELIANCE'); const [brokerStatus, setBrokerStatus] = useState({}); const [ingest, setIngest] = useState({running:false, completedSymbols:0, totalSymbols:0, inserted:0, failedSymbols:0, failures:[]}); /* discovery/bse state retained: the panel is gone but runDiscovery and runBse
   are still defined, and removing the state without removing them would break
   the page. */
const [discovery, setDiscovery] = useState({running:false, lines:[]}); const [bse, setBse] = useState({running:false}); const [universeJob, setUniverseJob] = useState({running:false}); const [prediction, setPrediction] = useState({running:false}); const [predictionTimeframe, setPredictionTimeframe] = useState('15m'); const [macro, setMacro] = useState({running:false, completedInstruments:0, totalInstruments:0, inserted:0, failed:0, failures:[]}); const [search, setSearch] = useState(''); const [quotes, setQuotes] = useState({}); const [candles, setCandles] = useState({}); const [status, setStatus] = useState('Connecting');
  const chartRef = useRef(null); const seriesRef = useRef(null); const chartHost = useRef(null);
  /* Timestamp of the last button press. The POST that starts the run and the
     first GET of /progress are in flight at the same time, so the GET can be
     answered first and return the PREVIOUS run's finished state -- which would
     re-enable the button and make the click look ignored. While a start is
     pending we ignore any "not running" reading. The 15s cap stops a run that
     fails instantly from leaving the UI stuck on "starting" forever. */
  const startingRef = useRef(0);
  const macroStartRef = useRef(0);
  /* Real Sharekhan ticks. The server now sends either a price or a STATUS
     message explaining why there is no price. Both are handled: a chart that
     keeps moving whether or not the feed works is worse than one that stops,
     because a dead session becomes indistinguishable from a quiet market. */
  useEffect(() => {
    const socket = new WebSocket(`ws://${location.host}/ws/prices`);
    const apply = tick => {
      setQuotes(old => ({...old, [tick.symbol]: tick}));
      setCandles(old => ({...old, [tick.symbol]: [...(old[tick.symbol] || []), tick].slice(-200)}));
    };
    socket.onopen = () => setStatus('Connecting to broker feed');
    socket.onclose = () => setStatus('Feed disconnected');
    socket.onerror = () => setStatus('Feed unavailable');
    socket.onmessage = event => {
      const message = JSON.parse(event.data);
      if (message.source === 'status') {
        // Say what is actually wrong rather than a generic "unavailable".
        setStatus({
          no_broker_session: 'No broker session — connect Sharekhan',
          no_instruments: 'Scrip codes unresolved',
          feed_down: 'Broker feed down',
          no_ticks: 'Connected — no ticks yet',
          ticks_unmatched: 'Ticks arriving but not matching instruments',
        }[message.state] || message.detail || 'Feed idle');
        return;
      }
      if (message.type === 'snapshot') { message.data.forEach(apply); return; }
      setStatus('Live market data');
      apply(message);
    };
    return () => socket.close();
  }, []);
  /* Broker session state, refreshed every minute so the "time left today"
     reading does not go stale while the dashboard sits open. sharekhan.html has
     already restored any saved session by the time we get here, so this only
     reads status rather than reconnecting. */
  useEffect(() => {
    const token = sessionStorage.getItem('authToken');
    if (!token) return;
    const headers = {Authorization: 'Bearer ' + token};
    const read = () => fetch('/api/sharekhan/session', {headers})
      .then(response => response.ok ? response.json() : null)
      .then(status => { if (status) setBrokerStatus(status); return status; })
      .catch(() => null);

    /* The access token is valid until 11:59 PM IST and is already stored,
       encrypted, against the user's account. So when this process has no token
       in memory -- after a backend restart, or simply a page opened in a new
       session -- pull the stored one back rather than sending the user to the
       connection page. Asking again for a token that is still good for hours is
       the thing to avoid. */
    const restoreThenRead = () => read().then(status => {
      if (status && status.present && !status.expiredLikely) return;
      return fetch('/api/sharekhan/restore', {method:'POST', headers})
        .then(response => response.ok ? response.json() : null)
        .then(restored => { if (restored) setBrokerStatus(restored); })
        .catch(() => {});
    });
    restoreThenRead();

    /* Poll for expiry. The retry also re-attempts a restore, which matters
       across midnight: the old token dies, a new one is stored by whoever
       reconnects, and this picks it up without a reload. */
    const timer = setInterval(restoreThenRead, 60000);
    return () => clearInterval(timer);
  }, []);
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
  /* Branch A prediction for the selected symbol. On demand, not polled: each
     call is a model forward pass, and firing it on a timer for a symbol nobody
     is looking at wastes the GPU. */
  const runPrediction = () => { const token = sessionStorage.getItem('authToken'); setPrediction({running:true}); fetch(`/api/prediction?symbol=${encodeURIComponent(selected)}&timeframe=${encodeURIComponent(predictionTimeframe)}`, {headers:{Authorization:'Bearer ' + token}}).then(response => response.text().then(text => { let body = null; try { body = JSON.parse(text); } catch (ignored) { } if (!response.ok) throw new Error(body && body.message ? body.message : String(text).slice(0, 300)); return body; })).then(body => setPrediction({running:false, result:body})).catch(error => setPrediction({running:false, error:String(error.message || error).slice(0, 300)})); };
  /* Universe expansion. Results shown in the panel, not the console -- long
     JSON in DevTools has repeatedly been unreadable, and /add takes long enough
     that a pending promise looks like a failure. */
  const runUniverse = (action) => { const token = sessionStorage.getItem('authToken'); setUniverseJob({running:true, action}); fetch('/api/universe/' + action, {method: action === 'coverage' ? 'GET' : 'POST', headers:{Authorization:'Bearer ' + token}}).then(response => response.text().then(text => { let body = null; try { body = JSON.parse(text); } catch (ignored) { } if (!response.ok) throw new Error(body && body.message ? body.message : String(text).slice(0, 300)); return body; })).then(body => setUniverseJob({running:false, action, result:body})).catch(error => setUniverseJob({running:false, action, error:String(error.message || error).slice(0, 300)})); };
  /* One-off BSE code matching. Result is shown in the panel rather than the
     console, which has proved hard to read reliably. */
  const runBse = () => { const token = sessionStorage.getItem('authToken'); setBse({running:true, message:'Reading the BSE instrument master…'}); fetch('/api/bse/resolve', {method:'POST', headers:{Authorization:'Bearer ' + token}}).then(response => response.text().then(text => { let body = null; try { body = JSON.parse(text); } catch (ignored) { } if (!response.ok) throw new Error(body && body.message ? body.message : String(text).slice(0, 300)); return body; })).then(body => { if (!body) throw new Error('Empty response from the server.'); if (body.error) throw new Error(body.error); setBse({running:false, message:`Matched ${body.matched} of ${body.companies} companies to BSE codes. ${body.missing} are not listed on BSE.`}); }).catch(error => setBse({running:false, failed:true, message:String(error.message || error).slice(0, 300)})); };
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
  return h('main', {className:'terminal'}, h('header', null, h('div', null, h('h1', null, 'StockPulse'), h('p', null, 'Market intelligence workspace')), h('div', {className:'feed-status'}, h('i', {className: status === 'Live market data' ? 'live' : ''}), status), /* Demat login. Disabled once a live broker session exists -- there is nothing
   to do on the connection page while connected, and an enabled button that
   leads somewhere pointless invites a needless round trip. It re-enables by
   itself when the token expires at 11:59 PM IST, which is exactly when it is
   needed again. */
h('button', {className: 'demat' + (brokerStatus.present && !brokerStatus.expiredLikely ? ' connected' : ''), onClick:() => location.href = 'sharekhan.html', disabled: !!(brokerStatus.present && !brokerStatus.expiredLikely), title: brokerStatus.detail || ''}, brokerStatus.present && !brokerStatus.expiredLikely ? 'Demat connected' : 'Login to Demat Account'),
h('div', {className:'user'}, (sessionStorage.getItem('authUser') || 'A').charAt(0).toUpperCase(), h('span', null, sessionStorage.getItem('authUser') || 'Analyst'), h('button', {className:'signout', onClick:signOut, title:'Sign out'}, 'Sign out'))),
/* Section tabs. Plain buttons that swap state -- no links, no page loads, so
   nothing here can open a new window or tear down the live price feed. */
h('nav', {className:'tabs'}, [['dashboard','Dashboard'],['watchlist','Watchlist'],['holdings','Holdings'],['positions','Positions']].map(([key, label]) => h('button', {key, className: view === key ? 'tab active' : 'tab', onClick:() => setView(key), 'aria-current': view === key ? 'page' : undefined}, label))),
h('section', {className:'indices'}, h(Index, {name:'NIFTY 50', value:'24,671.35', move:0.42}), h(Index, {name:'SENSEX', value:'80,449.61', move:0.36}), h(Index, {name:'WATCHLIST', value:`${Object.keys(quotes).length} / 4`, note:'symbols streaming'}), h(Index, {name:'MARKET STATUS', value:status === 'Live demo feed' ? 'Open' : 'Offline', note:status})), view === 'watchlist' ? h(WatchlistView, {quotes, selected, setSelected, search, setSearch, filteredSymbols, namesMap}) :
view === 'holdings' ? h(HoldingsView, {rows:portfolio.holdings, loading:portfolio.loading, error:portfolio.error, broker:brokerStatus, updatedAt:portfolio.updatedAt, feed, setFeed}) :
view === 'positions' ? h(PortfolioView, {title:'Positions', subtitle:'Refreshes every 15 seconds', rows:portfolio.positions, loading:portfolio.loading, error:portfolio.error, broker:brokerStatus, updatedAt:portfolio.updatedAt}) :
h('section', {className:'workspace'}, h('aside', {className:'watchlist panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Watchlist'), h('small', null, 'NSE equities')), h('button', {type:'button', 'aria-label':'Add symbol'}, '+')), h('label', {className:'search-box'}, h('span', null, 'Search'), h('input', {type:'search', value:search, onChange:event => setSearch(event.target.value), placeholder:'Search symbol or name', 'aria-label':'Search watchlist'})), filteredSymbols.map(symbol => h('button', {key:symbol, className:`ticker ${selected === symbol ? 'selected' : ''}`, onClick:() => setSelected(symbol)}, h('span', null, h('b', null, symbol), h('small', null, namesMap[symbol])), h('span', {className:'right'}, h('b', null, price(quotes[symbol]?.close)), h('small', {className:tone(change(quotes[symbol]))}, quotes[symbol] ? `${change(quotes[symbol]) >= 0 ? '+' : ''}${change(quotes[symbol]).toFixed(2)}%` : 'Waiting'))))), h('section', {className:'panel chart-panel'}, h('div', {className:'instrument'}, h('div', null, h('h2', null, selected), h('small', null, 'NSE - Live candles')), h('div', {className:'current-price'}, h('b', null, price(current?.close)), h('small', {className:tone(currentChange)}, `${currentChange >= 0 ? '+' : ''}${currentChange.toFixed(2)}% today`))), h('nav', null, ['1s','1m','5m','1D'].map(item => h('button', {key:item, className:item === '1s' ? 'active' : ''}, item)), h('span', null), h('button', null, 'Candles'), h('button', null, 'Indicators')), h('div', {ref:chartHost, className:'chart'}), h('div', {className:'metrics'}, h(Metric,{name:'Open',value:price(current?.open)}), h(Metric,{name:'Day high',value:price(current?.high)}), h(Metric,{name:'Day low',value:price(current?.low)}), h(Metric,{name:'Previous close',value:price(current?.previousClose)}))), h('aside', {className:'side'}, h('section', {className:'panel insight'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Insights'), h('small', null, 'Demo insights'))), h('div', {className:'sentiment'}, h('b', {className:tone(currentChange)}, currentChange >= 0 ? 'Bullish' : 'Cautious'), h('p', null, 'Live price movement is available. Prediction signals will appear here when the model is connected.')), /* Branch A prediction. Replaces the placeholder notice. */
h('div', {className:'prediction'},
  h('div', {className:'pred-controls'},
    h('select', {value:predictionTimeframe, onChange:event => setPredictionTimeframe(event.target.value), 'aria-label':'Prediction timeframe'},
      ['3m','5m','15m','45m','1h','1d'].map(item => h('option', {key:item, value:item}, item))),
    h('button', {className:'pred-run', onClick:runPrediction, disabled:prediction.running}, prediction.running ? 'Predicting…' : 'Predict')),
  prediction.error ? h('p', {className:'connection-error'}, prediction.error) :
  prediction.result ? h('div', null,
    h('b', {className: prediction.result.direction === 'BULLISH' ? 'up' : prediction.result.direction === 'BEARISH' ? 'down' : ''},
      `${prediction.result.direction}  ${(prediction.result.confidence * 100).toFixed(0)}%`),
    h('div', {className:'pred-bars'}, ['BEARISH','NEUTRAL','BULLISH'].map(name => h('div', {key:name, className:'pred-bar'},
      h('small', null, name.slice(0, 4)),
      h('i', {className: name === 'BULLISH' ? 'up' : name === 'BEARISH' ? 'down' : '', style:{width: Math.round((prediction.result.probabilities?.[name] || 0) * 100) + '%'}}),
      h('small', null, ((prediction.result.probabilities?.[name] || 0) * 100).toFixed(0) + '%')))),
    h('p', {className:'ingest-note'},
      `${prediction.result.pattern} · ${prediction.result.horizon_bars} bars ahead · as of ${String(prediction.result.window_end).replace('T', ' ').slice(0, 16)}`),
    /* Stated in the UI, not just the API: an uncalibrated softmax is a ranking,
       not a probability, and sizing a position off it would be wrong. */
    h('p', {className:'ingest-note'}, 'Confidence is uncalibrated — treat as a ranking, not a probability.'))
  : h('p', {className:'ingest-note'}, 'Select a symbol and press Predict.'))), h('section', {className:'panel news-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'News & Events'), h('small', null, 'Market updates'))), h('article', {className:'news-item'}, h('span', {className:'news-tag blue'}, 'MARKET'), h('b', null, 'NSE market session is currently open'), h('small', null, 'Live demo feed  Just now')), h('article', {className:'news-item'}, h('span', {className:'news-tag purple'}, 'EARNINGS'), h('b', null, 'Track quarterly results and corporate actions'), h('small', null, 'Events calendar  Coming soon')), h('article', {className:'news-item'}, h('span', {className:'news-tag amber'}, 'ALERT'), h('b', null, 'Set price alerts for your watchlist'), h('small', null, 'Notifications  Coming soon'))),  /* Broker connection lives on sharekhan.html, which every sign-in passes through
   before reaching this dashboard. Duplicating the form here meant two places to
   keep in step, and a second path that could set credentials without saving them
   to the user's account. This panel shows connection state only. */
h('section', {className:'panel connection-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Broker session'), h('small', null, 'Sharekhan'))), h('p', {className:brokerStatus.expiredLikely ? 'connection-error' : brokerStatus.present ? 'connection-success' : 'connection-error'}, brokerStatus.detail || 'Checking…'), h('button', {className:'connect-token', onClick:() => location.href = 'sharekhan.html'}, brokerStatus.present && !brokerStatus.expiredLikely ? 'Manage connection' : 'Connect broker')),
/* Historical download. Disabled without a live broker session, since every
   request would otherwise fail on auth 519 times in a row. */
h('section', {className:'panel connection-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Historical data'), h('small', null, 'Stocks, then macro'))), h('p', {className:'ingest-note'}, ingest.running ? (ingest.totalSymbols ? `${ingest.completedSymbols} / ${ingest.totalSymbols} symbols · ${ingest.inserted.toLocaleString('en-IN')} bars added${ingest.currentSymbol ? ' · ' + ingest.currentSymbol : ''}` : (ingest.phase || 'Starting…')) : ingest.completedSymbols ? `Last run: ${ingest.inserted.toLocaleString('en-IN')} bars added, ${ingest.failedSymbols} failed` : 'Downloads all 519 stocks, then oil, gold, the rupee and every index. Sharekhan keeps about 10 trading days of minute data, so run this daily to build history.'), ingest.running ? h('div', {className:'ingest-bar'}, h('i', {style:{width:(ingest.totalSymbols ? Math.round(ingest.completedSymbols / ingest.totalSymbols * 100) : 0) + '%'}})) : null, h('button', {className:'connect-token', onClick:startIngest, disabled:ingest.running || !brokerStatus.present || brokerStatus.expiredLikely}, ingest.running ? 'Downloading…' : 'Download historical data'), ingest.error ? h('p', {className:'connection-error'}, ingest.error) : (ingest.failures && ingest.failures.length ? h('p', {className:'connection-error'}, ingest.failures[0]) : null)),/* Commodities, currencies and indices. Futures contracts are re-resolved to the
   near month on every run, so this stays correct across expiries. */
h('section', {className:'panel connection-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Macro data'), h('small', null, 'Oil · Gold · Rupee · Indices'))), h('p', {className:'ingest-note'}, macro.running ? (macro.totalInstruments ? `${macro.completedInstruments} / ${macro.totalInstruments} · ${(macro.inserted||0).toLocaleString('en-IN')} bars${macro.currentInstrument ? ' · ' + macro.currentInstrument : ''}` : (macro.phase || 'Starting…')) : macro.completedInstruments ? `Last run: ${(macro.inserted||0).toLocaleString('en-IN')} bars added, ${macro.failed} failed` : 'Crude oil, gold, silver, gas, four currency pairs and every NSE/BSE index.'), macro.running ? h('div', {className:'ingest-bar'}, h('i', {style:{width:(macro.totalInstruments ? Math.round(macro.completedInstruments / macro.totalInstruments * 100) : 0) + '%'}})) : null, h('button', {className:'connect-token', onClick:startMacro, disabled:macro.running || !brokerStatus.present || brokerStatus.expiredLikely}, macro.running ? 'Downloading…' : 'Download macro data'), macro.error ? h('p', {className:'connection-error'}, macro.error) : (macro.failures && macro.failures.length ? h('p', {className:'connection-error'}, macro.failures[0]) : null)),
/* The Instruments panel (segment discovery + BSE code matching) was removed
   from the dashboard: both are ONE-OFF setup actions, already completed, and a
   permanently visible button for a job that never needs repeating is clutter.
   The endpoints remain -- /api/discovery/report and /api/bse/resolve -- so they
   can be re-run deliberately if the instrument masters ever change. */
/* Universe expansion: scan the NSE master, add tradable equities, check
   coverage. Scan writes nothing, so it is safe to press repeatedly. */
h('section', {className:'panel connection-panel'}, h('div', {className:'heading'}, h('div', null, h('h2', null, 'Universe'), h('small', null, 'NSE equities'))),
  h('p', {className:'ingest-note'},
    universeJob.running ? (universeJob.action === 'add' ? 'Adding companies and creating tables — this takes a minute…' : 'Reading the NSE instrument master…')
    : universeJob.error ? ''
    : universeJob.result && universeJob.action === 'scan' ? `${universeJob.result.candidates} new equities found · ${universeJob.result.alreadyHeld} already held · ${universeJob.result.candidatesWithIndustry} with industry`
    : universeJob.result && universeJob.action === 'add' ? `Added ${universeJob.result.inserted} companies, ${universeJob.result.tablesCreated} tables. Universe now ${universeJob.result.companyTotal}.`
    : universeJob.result && universeJob.action === 'coverage' ? `${universeJob.result.withData} of ${universeJob.result.companies} have data · ${universeJob.result.emptyTable} empty`
    : 'Scan the NSE master for tradable equities not yet in the database.'),
  universeJob.error ? h('p', {className:'connection-error'}, universeJob.error) : null,
  h('button', {className:'connect-token', onClick:() => runUniverse('scan'), disabled:universeJob.running || !brokerStatus.present || brokerStatus.expiredLikely}, universeJob.running && universeJob.action === 'scan' ? 'Scanning…' : 'Scan NSE'),
  h('button', {className:'connect-token', onClick:() => runUniverse('add'), disabled:universeJob.running || !brokerStatus.present || brokerStatus.expiredLikely}, universeJob.running && universeJob.action === 'add' ? 'Adding…' : 'Add to database'),
  h('button', {className:'connect-token', onClick:() => runUniverse('coverage'), disabled:universeJob.running}, 'Check coverage')),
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

/* Holdings, laid out to match Sharekhan's own DPSR statement.
   Order and labels are taken from that export so the screen reads the same way
   as the statement the user already knows. */
const HOLDING_COLUMNS = [
  ['SCRIP NAME','text'], ['EXCHANGE','text'], ['RECEIVABLE','int'],
  ['AVAILABLE QTY','int'],['PLEDGE QTY','int'], ['HOLD PRICE','money'], ['HOLD VALUE','money'], ['BSE LTP','money'],
  ['NSE PRICE','money'], ['MKT VALUE','money'], ["TODAYS PROFIT/LOSS",'signed'],
  ['TODAYS % CHANGE','pct'],
  ['TOTAL PROFIT/LOSS','signed'], ['TOTAL % CHANGE','pct'],
  ['MTF MARGIN VALUE','money'], ['MTF FUNDED QTY','int'],
  ['MTF COLLATERAL QTY','int'],
  ['TODAYS MTF P/L','signed'], ['COMM PLEDGE MARGIN','money']
];
/* Strip everything but letters and digits so "TODAYS PROFIT/LOSS" and an API
   key of "todaysProfitLoss" collapse to the same string. Matching this way
   avoids enumerating 30 guessed field names -- which is exactly the kind of
   guessing that has cost time on this integration already. */
const norm = text => String(text).toLowerCase().replace(/[^a-z0-9]/g, '');
/* Only for columns whose statement name genuinely differs from the API's. */
const HOLDING_ALIASES = {
  scripname: ['symbol','tradingsymbol','scrip','scripcode','name'],
  // Column renamed to NSE PRICE, so the alias key moves with it -- otherwise
  // the column matches nothing and shows "-" for every row.
  nseprice: ['nseltp','mktprice','ltp','lastprice','lasttradedprice','currentprice'],
  mktvalue: ['marketvalue','currentvalue'],
  holdprice: ['avgprice','averageprice','buyprice','avgbuyprice'],
  holdvalue: ['buyvalue','investedvalue','holdingvalue'],
  // "aval" is the field Sharekhan actually sends. Listed first so it wins over
  // the other spellings, and adding it here is what stops it appearing as its
  // own extra column.
  availableqty: ['aval','freeqty','avlqty','netqty','quantity','qty'],
  // The three pledge columns were collapsed into one; accept whichever the API
  // sends, preferring the total.
  pledgeqty: ['pledge','totalpledgeqty','eqpledgeqty','commpledgeqty'],
  totalprofitloss: ['pnl','profitloss','totalpl'],
  todaysprofitloss: ['daypnl','todaypnl','todayspl']
};
/* Fields deliberately dropped from the table. Without this they would come
   back automatically as "extra" columns on the right, which would undo the
   point of removing them. Total P/L is still computed for the summary tile --
   it is just not shown per row. */
const HOLDING_HIDDEN = new Set([
  'totalchange','eqpledgeqty','commpledgeqty',
  'totalpledgeqty','investmentqty','bigtradeqty','collateralvalue','mtfreceivable',
  'mtfrate','todaysmtfqty','mtfavailable','communpledgeqty',
  // Fields the API returns that carry no meaning for this view.
  'tradingallowed','pool','invstqty','dpmarginqty','dpmarginvalue','marginqty','cncqty','mf',
  'dp','customerid','dpqty'
]);
const rawValue = (row, label) => {
  const wanted = norm(label);
  const lookup = {};
  Object.keys(row).forEach(key => { lookup[norm(key)] = row[key]; });
  if (wanted in lookup) return lookup[wanted];
  for (const alias of (HOLDING_ALIASES[wanted] || [])) if (alias in lookup) return lookup[alias];
  return undefined;
};

/* Total quantity held. The API splits holdings across several buckets, so the
   headline quantity is whichever of these is populated -- summing them would
   double-count, since some are subsets of others. */
const heldQty = row => {
  for (const label of ['AVAILABLE QTY', 'DP QTY', 'INVESTMENT QTY']) {
    const found = numberOf(rawValue(row, label));
    if (found) return found;
  }
  return 0;
};

/* Columns the holdings API does not return but that follow arithmetically from
   what it does return, plus a price. Computing them here beats leaving five
   columns permanently blank -- but only where the inputs genuinely exist, so a
   missing price yields "-" rather than a fabricated zero. */
const derive = (row, label, quote) => {
  const qty = heldQty(row);
  const avg = numberOf(rawValue(row, 'HOLD PRICE'));
  const nse = quote ? numberOf(quote.ltp) : null;
  const bse = quote ? numberOf(quote.bseLtp) : null;

  /* Value the holding on the exchange it is actually held on. Each row carries
     an `exchange` field ("NSE"/"BSE"), and the two venues quote the same stock
     at slightly different prices -- pricing a BSE holding off the NSE tick
     would give a market value that never matches the broker's own statement.
     Falls back to the other venue when the preferred one has not ticked yet,
     since a marginally different price beats an empty cell. */
  const heldOn = String(rawValue(row, 'EXCHANGE') || 'NSE').toUpperCase();
  const preferBse = heldOn.startsWith('B');
  const ltp = preferBse ? (bse != null ? bse : nse) : (nse != null ? nse : bse);
  const prev = quote ? numberOf(quote.previousClose) : null;

  switch (norm(label)) {
    case 'holdvalue':  return (avg != null && qty) ? avg * qty : undefined;
    case 'nseprice':   return nse != null ? nse : undefined;
    case 'bseltp':     return bse != null ? bse : undefined;
    case 'mktvalue':   return (ltp != null && qty) ? ltp * qty : undefined;
    case 'todaysprofitloss':
      return (ltp != null && prev != null && qty) ? (ltp - prev) * qty : undefined;
    case 'todayspercentchange':
      return (ltp != null && prev) ? ((ltp - prev) / prev) * 100 : undefined;
    /* Total P/L is against the AVERAGE BUY PRICE, not yesterday's close --
       what the position has made since it was bought, rather than today's
       move. Both are shown because they answer different questions and can
       point opposite ways: a stock up today can still be deeply underwater. */
    case 'totalprofitloss':
      return (ltp != null && avg != null && qty) ? (ltp - avg) * qty : undefined;
    case 'totalpercentchange':
      return (ltp != null && avg) ? ((ltp - avg) / avg) * 100 : undefined;
    default: return undefined;
  }
};

/* Prefer what the broker actually sent; fall back to a computed value. */
const pickValue = (row, label, quotes) => {
  const direct = rawValue(row, label);
  if (direct != null && direct !== '' && !(typeof direct === 'number' && isNaN(direct))) return direct;
  const symbol = String(rawValue(row, 'SCRIP NAME') || '').toUpperCase();
  return derive(row, label, quotes && quotes[symbol]);
};
const numberOf = value => { const parsed = typeof value === 'number' ? value : parseFloat(String(value).replace(/,/g, '')); return isNaN(parsed) ? null : parsed; };
const fmt = (value, kind) => {
  if (value == null || value === '') return '-';
  if (kind === 'text') return String(value);
  const amount = numberOf(value);
  if (amount == null) return String(value);
  if (kind === 'int') return amount.toLocaleString('en-IN');
  if (kind === 'pct') return `${amount >= 0 ? '+' : ''}${amount.toFixed(2)}%`;
  return `${amount >= 0 ? '' : '-'}${Math.abs(amount).toLocaleString('en-IN', {minimumFractionDigits:2, maximumFractionDigits:2})}`;
};

function HoldingsView({rows, loading, error, broker, updatedAt, feed, setFeed}) {
  /* Prices for the held symbols, from our own stored bars. Fetched once per
     holdings set rather than per row, and keyed off the symbol list so it does
     not refire on every refresh that returns the same stocks. */
  const [quotes, setQuotes] = useState({});
  const symbolKey = (rows || []).map(row => rawValue(row, 'SCRIP NAME')).join(',');
  useEffect(() => {
    if (!symbolKey) return;
    const token = sessionStorage.getItem('authToken');
    if (!token) return;
    /* Live ticks from the broker's WebSocket. The request both sets the watched
       set and returns current prices, so the subscription always matches what
       is on screen. NC and BC together give the NSE price and the BSE LTP for
       the same row. */
    const read = () => fetch('/api/live/watch', {
        method:'POST',
        headers:{'Content-Type':'application/json', Authorization:'Bearer ' + token},
        body: JSON.stringify({symbols: symbolKey.split(','), exchanges:['NC','BC']})
      })
      .then(response => response.ok ? response.json() : null)
      .then(body => {
        if (!body || !body.prices) return;
        // Flatten to { SYMBOL: {ltp, bseLtp, previousClose} } so the column
        // logic stays unaware of exchange plumbing.
        const flat = {};
        Object.entries(body.prices).forEach(([symbol, bySegment]) => {
          const nse = bySegment.NC || {}, bse = bySegment.BC || {};
          flat[symbol] = {
            ltp: nse.ltp != null ? nse.ltp : bse.ltp,
            bseLtp: bse.ltp,
            previousClose: nse.previousClose != null ? nse.previousClose : bse.previousClose,
            asOf: nse.receivedAt || bse.receivedAt,
            // "close" means the market is shut and these are closing prices,
            // not live quotes. Saying so is the difference between a stale
            // number and a number the user knows is stale.
            source: nse.source || bse.source || 'live'
          };
        });
        setQuotes(flat);
        setFeed(body.feed || {});
      })
      .catch(() => {});
    read();
    /* Two seconds: ticks arrive continuously on the socket, so this is only how
       often the browser picks up the latest snapshot -- it costs one local
       request, not a broker request. */
    const timer = setInterval(() => { if (!document.hidden) read(); }, 2000);
    return () => clearInterval(timer);
  }, [symbolKey]);

  /* Every price came from a completed bar rather than a tick -- i.e. the market
     is shut. Checked across all symbols so one stale entry does not mislabel a
     live session. */
  const quoteValues = Object.values(quotes);
  const usingClose = quoteValues.length > 0 && quoteValues.every(quote => quote.source === 'close');
  const shell = children => h('section', {className:'panel table-panel'},
    h('div', {className:'heading'}, h('div', null, h('h2', null, 'Holdings'), h('small', null, 'Demat holdings · refreshes every minute')),
      /* Feed state, not just a timestamp: a stale price with a fresh clock
         beside it is worse than no clock at all, so say plainly whether ticks
         are actually arriving. */
      h('small', {className: usingClose ? 'ingest-note' : (feed && feed.connected ? 'live-stamp' : 'connection-error')},
        usingClose
          ? 'Market closed · showing closing prices'
          : feed && feed.connected
            ? `● LIVE · ${feed.streaming || 0} streaming` + (updatedAt ? ' · ' + updatedAt.toLocaleTimeString('en-IN') : '')
            : (feed && feed.error ? 'Feed: ' + feed.error : 'Feed connecting…'))), children);

  if (!broker || !broker.present || broker.expiredLikely) return shell(h('div', null, h('p', {className:'empty-search'}, 'Connect your Sharekhan session to see holdings.'), h('button', {className:'connect-token', onClick:() => location.href = 'sharekhan.html'}, 'Login to Demat Account')));
  if (loading) return shell(h('p', {className:'empty-search'}, 'Loading…'));
  if (error) return shell(h('p', {className:'connection-error'}, error));
  if (!rows || rows.length === 0) return shell(h('p', {className:'empty-search'}, 'No holdings to show.'));

  /* Columns the statement does not list but the API returned anyway. Appended
     rather than dropped: silently hiding broker data would be worse than an
     extra column, and it shows which fields are actually available. */
  const known = new Set(HOLDING_COLUMNS.map(([label]) => norm(label)));
  Object.values(HOLDING_ALIASES).flat().forEach(alias => known.add(alias));
  HOLDING_HIDDEN.forEach(hidden => known.add(hidden));
  const extras = Object.keys(rows[0]).filter(key => !known.has(norm(key)));

  const totalPl = rows.reduce((sum, row) => sum + (numberOf(pickValue(row, 'TOTAL PROFIT/LOSS', quotes)) || 0), 0);
  const dayPl = rows.reduce((sum, row) => sum + (numberOf(pickValue(row, "TODAYS PROFIT/LOSS", quotes)) || 0), 0);
  const invested = rows.reduce((sum, row) => sum + (numberOf(pickValue(row, 'HOLD VALUE', quotes)) || 0), 0);
  const marketValue = rows.reduce((sum, row) => sum + (numberOf(pickValue(row, 'MKT VALUE', quotes)) || 0), 0);
  /* Portfolio return is weighted by position size -- total P/L over total
     invested -- not the average of the per-row percentages. Averaging those
     would let a tiny position down 60% count as heavily as the largest holding,
     which misstates the portfolio badly. */
  const totalPct = invested ? (totalPl / invested) * 100 : null;

  return shell(h('div', null,
    h('div', {className:'metrics'},
      h(Metric, {name:'Holdings', value:String(rows.length)}),
      h(Metric, {name:'Invested', value:fmt(invested, 'money')}),
      h(Metric, {name:'Current value', value:fmt(marketValue, 'money')}),
      h(Metric, {name:"Today's P/L", value:fmt(dayPl, 'signed')}),
      h(Metric, {name:'Total P/L', value:fmt(totalPl, 'signed')}),
      h(Metric, {name:'Total % change', value: totalPct == null ? '-' : fmt(totalPct, 'pct')})),
    h('div', {className:'table-scroll'}, h('table', {className:'grid'},
      h('thead', null, h('tr', null,
        HOLDING_COLUMNS.map(([label, kind]) => h('th', {key:label, className: kind === 'text' ? '' : 'num'}, label)),
        extras.map(key => h('th', {key, className:'num'}, key)))),
      h('tbody', null, rows.map((row, index) => h('tr', {key:index},
        HOLDING_COLUMNS.map(([label, kind]) => {
          const value = pickValue(row, label, quotes);
          const amount = numberOf(value);
          const signed = (kind === 'signed' || kind === 'pct') && amount != null && amount !== 0;
          return h('td', {key:label, className: (kind === 'text' ? '' : 'num') + (signed ? ' ' + tone(amount) : '')}, fmt(value, kind));
        }),
        extras.map(key => h('td', {key, className:'num'}, row[key] == null ? '-' : String(row[key]))))))))));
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
const css = `*{box-sizing:border-box}body{margin:0;background:#09111f;color:#edf3ff;font-family:Inter,system-ui,sans-serif}.terminal{max-width:1580px;margin:auto;padding:25px}header{display:flex;align-items:center;gap:20px;margin-bottom:22px}h1,h2,p{margin:0}h1{font-size:24px;letter-spacing:-1px}header p,small{display:block;color:#8798bb;font-size:12px;margin-top:4px}.feed-status{margin-left:auto;color:#a7b7d6;font-size:12px}.demat{background:#2b4f8d;border:1px solid #3a63aa;border-radius:7px;color:#f3f7ff;font:inherit;font-size:12px;padding:8px 14px;cursor:pointer;white-space:nowrap}.demat:hover{background:#33599c}.demat:disabled,.demat.connected{background:#12301f;border-color:#1f5c3c;color:#2dd4a8;cursor:default}.feed-status i{display:inline-block;width:8px;height:8px;border-radius:50%;background:#f59e0b;margin-right:7px}.feed-status i.live{background:#2dd4a8;box-shadow:0 0 10px #2dd4a8}.user{display:flex;align-items:center;gap:8px}.user::first-letter{background:#304c81}.user span{font-size:13px}.signout{margin-left:10px;background:#1b2b4a;border:1px solid #314a76;border-radius:6px;color:#b7c7e5;font-size:11px;padding:5px 10px;cursor:pointer}.signout:hover{background:#25395f}.indices{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:18px}.indices article,.panel{background:#111b31;border:1px solid #223354;border-radius:13px}.indices article{padding:15px 17px}.indices b,.metrics b{display:block;font-size:17px;margin:5px 0}.indices em{font-size:12px;font-style:normal;color:#8495b9}.up{color:#2dd4a8!important}.down{color:#fb7185!important}.workspace{display:grid;grid-template-columns:245px minmax(460px,1fr) 255px;gap:18px}.panel{padding:16px}.heading{display:flex;justify-content:space-between}.heading h2{font-size:14px}.heading button{background:#1b2b4a;border:1px solid #314a76;border-radius:6px;color:#b7c7e5;font-size:18px;width:28px}.search-box{display:flex;align-items:center;gap:7px;background:#0c1529;border:1px solid #2a3d63;border-radius:8px;padding:8px 9px;margin:14px 0 7px;color:#8193b8}.search-box:focus-within{border-color:#5b84cf;box-shadow:0 0 0 2px #29497a}.search-box input{background:transparent;border:0;outline:0;color:#edf3ff;width:100%;font:inherit;font-size:12px}.search-box input::placeholder{color:#6f82a8}.empty-search{font-size:12px;color:#8394b9;text-align:center;padding:20px 5px}.ticker{border:0;border-radius:9px;background:transparent;color:#edf3ff;width:100%;padding:12px 9px;display:flex;justify-content:space-between;text-align:left;margin-top:8px;cursor:pointer}.ticker:hover,.ticker.selected{background:#1b2a49}.ticker b{font-size:13px;display:block}.right{text-align:right}.chart-panel{padding:19px}.instrument{display:flex;justify-content:space-between}.instrument h2{font-size:20px}.current-price{text-align:right}.current-price b{display:block;font-size:22px}.current-price small{font-size:12px}.chart-panel nav{display:flex;gap:6px;margin:18px 0 12px}.chart-panel nav span{flex:1}.chart-panel nav button{background:transparent;border:1px solid transparent;border-radius:6px;color:#8fa0c2;padding:6px 9px;font-size:12px}.chart-panel nav button.active{background:#2a4778;color:white}.chart-panel nav button:nth-last-child(-n+2){border-color:#2d416a}.chart{min-height:450px}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:14px}.metrics article{background:#0c1529;padding:12px;border-radius:9px}.metrics b{font-size:13px}.side{display:grid;align-content:start;gap:18px}.sentiment{margin:16px 0 12px;background:#0c1529;border-radius:9px;padding:13px}.sentiment p{font-size:12px;color:#90a1c1;line-height:1.5;margin-top:8px}.notice{background:#332919;border:1px solid #5a4729;color:#e6b45d;padding:9px;border-radius:7px;font-size:11px}.activity p{font-size:12px;color:#9daed0;margin-top:14px}.connection-panel{padding:15px}.save-credentials,.generate-token,.connect-token{width:100%;border:0;border-radius:7px;padding:9px;margin-top:13px;background:#2b4f8d;color:#f3f7ff;font-size:12px;cursor:pointer}.save-credentials{background:#234d72}.save-credentials:disabled{opacity:.45;cursor:not-allowed}.token-input{width:100%;margin-top:10px;padding:9px;border-radius:7px;border:1px solid #2a3d63;background:#0c1529;color:#edf3ff;outline:0}.token-input:focus{border-color:#5b84cf}.connect-token{background:#183b6b}.connect-token:disabled{opacity:.45;cursor:not-allowed}.ingest-note{font-size:11px;line-height:1.5;color:#8fa0c2;margin-top:10px}.ingest-bar{height:4px;border-radius:3px;background:#1a2745;margin-top:9px;overflow:hidden}.ingest-bar i{display:block;height:100%;background:#2dd4a8;transition:width .4s ease}.connection-success,.connection-error{font-size:11px;line-height:1.4;margin-top:10px}.connection-success{color:#2dd4a8}.connection-error{color:#fb7185}.tabs{display:flex;gap:6px;margin-bottom:18px;border-bottom:1px solid #223354}.tab{background:transparent;border:0;border-bottom:2px solid transparent;color:#8fa0c2;padding:9px 16px;font:inherit;font-size:13px;cursor:pointer;margin-bottom:-1px}.tab:hover{color:#cfdcf5}.tab.active{color:#edf3ff;border-bottom-color:#4a7fd0}.table-panel{padding:18px}.live-stamp{color:#2dd4a8;font-size:11px;white-space:nowrap}.prediction{margin:14px 0 4px;background:#0c1529;border-radius:9px;padding:13px}.pred-controls{display:flex;gap:8px;margin-bottom:10px}.pred-controls select{flex:0 0 74px;background:#111b31;border:1px solid #2a3d63;border-radius:6px;color:#edf3ff;padding:6px;font:inherit;font-size:12px}.pred-run{flex:1;background:#2b4f8d;border:0;border-radius:6px;color:#f3f7ff;padding:7px;font-size:12px;cursor:pointer}.pred-run:hover{background:#33599c}.pred-run:disabled{opacity:.45;cursor:not-allowed}.prediction b{display:block;font-size:16px;margin-bottom:9px}.pred-bars{display:grid;gap:5px}.pred-bar{display:grid;grid-template-columns:34px 1fr 34px;align-items:center;gap:7px}.pred-bar small{font-size:10px;color:#8798bb}.pred-bar small:last-child{text-align:right}.pred-bar i{display:block;height:6px;border-radius:3px;background:#3a4d73;min-width:2px;transition:width .3s ease}.pred-bar i.up{background:#2dd4a8}.pred-bar i.down{background:#fb7185}.table-scroll{overflow-x:auto;margin-top:14px}table.grid{width:100%;border-collapse:collapse;margin-top:12px;font-size:12px}table.grid th{text-align:left;color:#8798bb;font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.4px;padding:9px 12px;border-bottom:1px solid #223354;white-space:nowrap}table.grid td{padding:10px 12px;border-bottom:1px solid #18253f;white-space:nowrap}table.grid td.num,table.grid th.num{text-align:right}table.grid tbody tr{cursor:pointer}table.grid tbody tr:hover{background:#16233d}table.grid tbody tr.selected{background:#1b2a49}.news-panel{padding-bottom:10px}.news-item{border-top:1px solid #223354;padding:12px 0 2px;margin-top:11px}.news-item b{display:block;font-size:12px;line-height:1.4;margin:7px 0 4px}.news-item small{font-size:10px}.news-tag{display:inline-block;border-radius:4px;padding:3px 6px;font-size:9px;font-weight:700;letter-spacing:.5px}.news-tag.blue{background:#183b6b;color:#75b6ff}.news-tag.purple{background:#38255f;color:#c4a2ff}.news-tag.amber{background:#514021;color:#f2c568}@media(max-width:1120px){.workspace{grid-template-columns:225px 1fr}.side{display:none}}@media(max-width:700px){.terminal{padding:15px}.indices{grid-template-columns:repeat(2,1fr)}.workspace{grid-template-columns:1fr}.watchlist{order:2}.chart{min-height:360px}.metrics{grid-template-columns:repeat(2,1fr)}}`; document.head.insertAdjacentHTML('beforeend', `<style>${css}</style>`); ReactDOM.createRoot(document.getElementById('root')).render(h(App));







