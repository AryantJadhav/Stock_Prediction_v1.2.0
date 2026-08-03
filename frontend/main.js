const { app, BrowserWindow } = require('electron');
const path = require('path');

app.setPath('userData', path.join(__dirname, '.electron-data'));
app.commandLine.appendSwitch('no-sandbox');

/** Explain the actual problem and let the user retry once the backend is up. */
function showBackendOffline(win) {
  const page = `
    <body style="margin:0;height:100vh;display:grid;place-items:center;background:#09111f;
                 color:#edf3ff;font-family:system-ui,sans-serif">
      <div style="text-align:center;max-width:430px;padding:30px">
        <h2 style="margin:0 0 10px;font-weight:500">Backend not running</h2>
        <p style="color:#8798bb;font-size:13px;line-height:1.6">
          StockPulse loads its interface from the backend on port 8081. Start it, then retry:
        </p>
        <pre style="text-align:left;background:#111b31;border:1px solid #223354;border-radius:8px;
                    padding:12px;font-size:12px;color:#a7b7d6;overflow:auto">cd backend
java -jar target\\backend-1.0.0.jar</pre>
        <button onclick="location.href='http://localhost:8081/login.html'"
                style="margin-top:16px;padding:10px 20px;border:0;border-radius:8px;
                       background:#2d5bff;color:#fff;font-size:13px;cursor:pointer">Retry</button>
      </div>
    </body>`;
  win.loadURL('data:text/html;charset=utf-8,' + encodeURIComponent(page));
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1200,
    height: 800,
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true
    }
  });
  win.webContents.on('console-message', (_event, _level, message, line, sourceId) => console.log('[renderer] ' + sourceId + ':' + line + ' ' + message));
  win.webContents.on('did-fail-load', (_event, errorCode, errorDescription, validatedURL) => console.error('[load] ' + errorCode + ' ' + errorDescription + ' ' + validatedURL));
  // Loaded over http from the backend, NOT via loadFile. Two reasons: Clerk
  // will not initialise on a file:// page (null origin), and sessionStorage is
  // scoped per origin, so login and dashboard have to share one. The backend
  // serves this same folder -- see spring.web.resources.static-locations.
  const HOME = 'http://localhost:8081/login.html';

  win.loadURL(HOME).catch(() => showBackendOffline(win));
  // A refused connection lands on Chromium's error page, which gives no hint
  // that the cause is simply "backend not started yet".
  win.webContents.on('did-fail-load', (_event, code, description, url) => {
    if (url && url.startsWith('http://localhost:8081')) showBackendOffline(win);
  });
}

app.whenReady().then(() => {
  createWindow();
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});