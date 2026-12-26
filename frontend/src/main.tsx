import ReactDOM from "react-dom/client";
import App from "./App";
import { StreetViewer } from "./interactive/StreetViewer";

const street = new URLSearchParams(location.search).get("street");
ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  street ? <div style={{position: "fixed", inset: 0}}><StreetViewer slug={street} /></div> : <App />
);
