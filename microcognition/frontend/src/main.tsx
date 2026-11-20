import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { backendAddress } from "./goalClient";
import "./styles.css";

async function mount() {
  if (!backendAddress()) {
    const { prepareIsolation } = await import("./browser/isolation");
    if (await prepareIsolation()) return;
    if (localStorage.getItem("mc-browser-reminders") === "true")
      (await import("./browser/transport")).startReminderChecks();
  }
  ReactDOM.createRoot(document.getElementById("root")!).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>,
  );
}
void mount();
