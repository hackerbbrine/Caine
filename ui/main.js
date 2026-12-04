'use strict';

const { app, BrowserWindow, Menu, shell, ipcMain, dialog } = require('electron');
const path  = require('path');
const fs    = require('fs');
const net   = require('net');
const { spawn } = require('child_process');

const isDev = process.env.NODE_ENV === 'development';
const WS_PORT = 7734;

// ── Security: disable remote module, keep Node out of renderer ──────────────
app.commandLine.appendSwitch('disable-features', 'OutOfBlinkCors');

// ════════════════════════════════════════════════════════════════════════════
//  CAINE brain lifecycle — the app launches and supervises the Lisp brain so
//  the user just opens one program instead of starting a server by hand.
// ════════════════════════════════════════════════════════════════════════════
let brainProc = null;

// Where caine.lisp lives: the project root in dev, or bundled resources when packaged.
function brainRoot() {
  const devRoot = path.join(__dirname, '..');
  if (fs.existsSync(path.join(devRoot, 'caine.lisp'))) return devRoot;
  const resRoot = path.join(process.resourcesPath || '', 'caine');
  if (fs.existsSync(path.join(resRoot, 'caine.lisp'))) return resRoot;
  return devRoot;
}

// Locate the SBCL executable: PATH first, then the standard Windows install dir.
function findSbcl() {
  if (process.platform === 'win32') {
    const std = 'C:\\Program Files\\Steel Bank Common Lisp\\sbcl.exe';
    if (fs.existsSync(std)) return std;
  }
  return 'sbcl'; // rely on PATH; spawn 'error' handles absence
}

// Resolve once something is listening on the WS port (brain is accepting clients).
function portOpen(port) {
  return new Promise((resolve) => {
    const sock = net.connect(port, '127.0.0.1');
    sock.setTimeout(700);
    sock.on('connect', () => { sock.destroy(); resolve(true); });
    sock.on('error',   () => resolve(false));
    sock.on('timeout', () => { sock.destroy(); resolve(false); });
  });
}

async function startBrain() {
  if (await portOpen(WS_PORT)) {        // a brain is already running — just use it
    console.log('[brain] already running on', WS_PORT);
    return;
  }
  const root = brainRoot();
  const lisp = path.join(root, 'caine.lisp');
  if (!fs.existsSync(lisp)) { console.log('[brain] caine.lisp not found:', lisp); return; }
  const sbcl = findSbcl();
  console.log('[brain] launching', sbcl, 'in', root);
  brainProc = spawn(sbcl,
    ['--dynamic-space-size', '2048', '--load', 'caine.lisp',
     '--eval', '(caine:main :interactive nil)'],
    { cwd: root, windowsHide: true });

  brainProc.stdout.on('data', d => process.stdout.write('[brain] ' + d));
  brainProc.stderr.on('data', d => process.stderr.write('[brain] ' + d));
  brainProc.on('error', (e) => {
    console.log('[brain] spawn failed:', e.message);
    dialog.showMessageBox({
      type: 'warning',
      title: 'CAINE brain could not start',
      message: 'The CAINE neural substrate could not be launched (SBCL not found).',
      detail: 'Install SBCL, then reopen CAINE:\n\n    winget install SBCL.SBCL\n\n' +
              'Until then the dashboard will read "NO CARRIER". ' +
              'You can also run the brain yourself:\n\n    sbcl --load caine.lisp --eval "(caine:main)"',
    });
    brainProc = null;
  });
  brainProc.on('exit', (code, sig) => {
    console.log('[brain] exited code=' + code + ' sig=' + sig);
    brainProc = null;
  });
}

function stopBrain() {
  if (!brainProc) return;
  try {
    if (process.platform === 'win32') {
      // Ensure the whole SBCL process tree dies.
      spawn('taskkill', ['/pid', String(brainProc.pid), '/f', '/t']);
    } else {
      brainProc.kill('SIGTERM');
    }
  } catch (_) {}
  brainProc = null;
}

function createWindow() {
  const win = new BrowserWindow({
    width:           1600,
    height:          950,
    minWidth:        1200,
    minHeight:       700,
    backgroundColor: '#080810',
    title:           'CAINE — Mission Control',
    icon:            path.join(__dirname, 'assets', 'icon.png'),   // optional
    webPreferences: {
      preload:          path.join(__dirname, 'preload.js'),
      nodeIntegration:  false,
      contextIsolation: true,
      webSecurity:      true,
      // Allow loading Three.js from jsDelivr CDN
      // CSP is also set via meta tag in index.html
    },
    show: false,   // show after ready-to-show to avoid white flash
  });

  win.loadFile(path.join(__dirname, 'index.html'));

  win.once('ready-to-show', () => win.show());

  // Open DevTools in dev mode
  if (isDev) {
    win.webContents.openDevTools({ mode: 'detach' });
  }

  // Open external links in the OS browser, not in Electron
  win.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: 'deny' };
  });

  return win;
}

// ── App lifecycle ─────────────────────────────────────────────────────────────
app.whenReady().then(() => {
  buildMenu();
  startBrain();      // launch the Lisp brain alongside the UI
  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});

// Tear the brain down with the app so we never orphan an SBCL process.
app.on('before-quit', stopBrain);
app.on('will-quit',   stopBrain);
process.on('exit',    stopBrain);

// ── IPC: renderer can ask for app version ────────────────────────────────────
ipcMain.handle('app-version', () => app.getVersion());

// ── IPC: CAINE storage root path ─────────────────────────────────────────────
ipcMain.handle('get-storage-root', () => {
  const local = process.env.LOCALAPPDATA
    || path.join(app.getPath('home'), 'AppData', 'Local');
  return path.join(local, 'CAINE');
});

// ── IPC: list a directory (one level deep) ───────────────────────────────────
ipcMain.handle('fs-list-dir', (_event, dirPath) => {
  try {
    const entries = fs.readdirSync(dirPath, { withFileTypes: true });
    return entries
      .sort((a, b) => {
        if (a.isDirectory() !== b.isDirectory())
          return a.isDirectory() ? -1 : 1;
        return a.name.localeCompare(b.name);
      })
      .map(e => {
        const full = path.join(dirPath, e.name);
        let size = 0, mtime = 0;
        try {
          const st = fs.statSync(full);
          size  = st.size;
          mtime = st.mtimeMs;
        } catch (_) {}
        return { name: e.name, path: full, isDir: e.isDirectory(), size, mtime };
      });
  } catch (err) {
    return { error: err.message };
  }
});

// ── IPC: open a file with the default OS handler ─────────────────────────────
ipcMain.handle('fs-open-item', (_event, itemPath) => {
  shell.openPath(itemPath);
});

// ── Menu ──────────────────────────────────────────────────────────────────────
function buildMenu() {
  const template = [
    {
      label: 'CAINE',
      submenu: [
        { label: 'About CAINE Mission Control', role: 'about' },
        { type: 'separator' },
        { label: 'Quit', accelerator: 'CmdOrCtrl+Q', role: 'quit' },
      ],
    },
    {
      label: 'View',
      submenu: [
        { label: 'Reload', accelerator: 'CmdOrCtrl+R', role: 'reload' },
        { label: 'Force Reload', accelerator: 'CmdOrCtrl+Shift+R', role: 'forceReload' },
        { type: 'separator' },
        { label: 'Toggle DevTools', accelerator: 'F12', role: 'toggleDevTools' },
        { type: 'separator' },
        { label: 'Actual Size',  accelerator: 'CmdOrCtrl+0',       role: 'resetZoom' },
        { label: 'Zoom In',      accelerator: 'CmdOrCtrl+Plus',     role: 'zoomIn' },
        { label: 'Zoom Out',     accelerator: 'CmdOrCtrl+Minus',    role: 'zoomOut' },
        { type: 'separator' },
        { label: 'Toggle Fullscreen', accelerator: 'F11', role: 'togglefullscreen' },
      ],
    },
    {
      label: 'Window',
      submenu: [
        { label: 'Minimize', role: 'minimize' },
        { label: 'Zoom',     role: 'zoom' },
      ],
    },
  ];

  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}
