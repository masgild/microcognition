import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./styles.css";

async function mount() {
  if (import.meta.env.VITE_PAGES_BROWSER === "true") {
    const { prepareIsolation } = await import("./browser/isolation");
    if (await prepareIsolation()) return;
  }
  ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
}
void mount();
