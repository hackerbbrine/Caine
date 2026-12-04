'use strict';

const { contextBridge, ipcRenderer } = require('electron');

// Expose a minimal, safe API to the renderer via window.caine
contextBridge.exposeInMainWorld('caine', {
  // App version
  version: () => ipcRenderer.invoke('app-version'),

  // Storage root path  (e.g. C:\Users\…\AppData\Local\CAINE)
  getStorageRoot: () => ipcRenderer.invoke('get-storage-root'),

  // Filesystem helpers
  fs: {
    list:     (dirPath)  => ipcRenderer.invoke('fs-list-dir',   dirPath),
    openItem: (itemPath) => ipcRenderer.invoke('fs-open-item',  itemPath),
  },
});
