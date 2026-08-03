const { app, BrowserWindow } = require('electron');
const path = require('path');

app.setPath('userData', path.join(__dirname, '.electron-data'));
app.commandLine.appendSwitch('no-sandbox');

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
  win.loadFile(path.join(__dirname, 'index.html'));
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