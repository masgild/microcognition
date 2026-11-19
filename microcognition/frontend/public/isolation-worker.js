// Retire registrations from the old browser inference runtime on its next update.
self.addEventListener("install", (event) => event.waitUntil(self.skipWaiting()));
self.addEventListener("activate", (event) => event.waitUntil(self.registration.unregister()));
