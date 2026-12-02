// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { SetupScreen } from "./SetupScreen";

const inspection = {
  display_name: "scores.csv",
  columns: ["label", "p", "id"],
  dtypes: { label: "String", p: "String", id: "String" },
  sample_rows: 1, preview: [{ label: "yes", p: "0.98", id: "r1" }],
  suggestions: [
    { column: "label", role: "truth", reason: "Two classes." },
    { column: "p", role: "prediction", reason: "Bounded score." },
    { column: "id", role: "id", reason: "Unique keys." },
  ],
  warnings: ["Suggestions are provisional."], upload_handle: null,
};
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

test("setup is idle until invoked; demo posts its preset and launch token", async () => {
  const fetch = vi.fn().mockResolvedValue(Response.json({}));
  vi.stubGlobal("fetch", fetch);
  const loaded = vi.fn();
  render(<SetupScreen token="secret" onLoaded={loaded} />);
  expect(fetch).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Six-row example" }));
  await waitFor(() => expect(loaded).toHaveBeenCalledOnce());
  const [url, init] = fetch.mock.calls[0];
  expect(url).toBe("/api/dataset/load");
  expect(init.headers.get("X-EvalScope-Token")).toBe("secret");
  expect(JSON.parse(init.body)).toEqual({ preset: "six-row" });
});

test("retains inspected source and edited mappings after full-table validation fails", async () => {
  const fetch = vi.fn().mockResolvedValueOnce(Response.json(inspection))
    .mockResolvedValueOnce(Response.json({ detail: "Unknown positive class." }, { status: 422 }))
    .mockResolvedValueOnce(Response.json({}));
  vi.stubGlobal("fetch", fetch);
  const loaded = vi.fn();
  render(<SetupScreen token="launch" onLoaded={loaded} />);
  const path = screen.getByLabelText("Local file path");
  fireEvent.change(path, { target: { value: "/scores.csv" } });
  fireEvent.click(screen.getByRole("button", { name: "Inspect path" }));
  await screen.findByText("Suggestions are provisional.");
  expect(fetch.mock.calls[0][0]).toBe("/api/dataset/inspect");
  expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({ path: "/scores.csv" });
  expect(screen.getByText("0.98")).toBeTruthy();
  fireEvent.change(path, { target: { value: "/not-inspected.csv" } });
  fireEvent.change(screen.getByLabelText("Model 1 name"), { target: { value: "Candidate" } });
  fireEvent.change(screen.getByLabelText("Prediction kind 1"), { target: { value: "prob" } });
  fireEvent.change(screen.getByLabelText(/Positive label/), { target: { value: "no" } });
  fireEvent.click(screen.getByRole("button", { name: "Load dataset" }));
  await screen.findByText("Unknown positive class.");
  expect(loaded).not.toHaveBeenCalled();
  fireEvent.change(screen.getByLabelText(/Positive label/), { target: { value: "yes" } });
  fireEvent.click(screen.getByRole("button", { name: "Load dataset" }));
  await waitFor(() => expect(loaded).toHaveBeenCalledOnce());
  expect(JSON.parse(fetch.mock.calls[2][1].body)).toEqual({
    path: "/scores.csv", models: { Candidate: "p:prob" }, y_true: "label", id_col: "id",
    pos_label: "yes", exclude_cols: [],
  });
});

test("uploads one multipart file then loads by handle without sending the file again", async () => {
  const fetch = vi.fn().mockResolvedValueOnce(Response.json({ ...inspection, upload_handle: "handle" }))
    .mockResolvedValueOnce(Response.json({}));
  vi.stubGlobal("fetch", fetch);
  const loaded = vi.fn();
  render(<SetupScreen token="token" onLoaded={loaded} />);
  const file = new File(["data"], "scores.parquet");
  fireEvent.drop(screen.getByText("Drop a file here or browse"), { dataTransfer: { files: [file] } });
  await screen.findByText("Suggestions are provisional.");
  expect(fetch.mock.calls[0][1].headers.get("Content-Type")).toBeNull();
  expect(fetch.mock.calls[0][1].headers.get("X-EvalScope-Token")).toBe("token");
  expect(fetch.mock.calls[0][1].body.get("file").name).toBe("scores.parquet");
  fireEvent.click(screen.getByRole("button", { name: "Load dataset" }));
  await waitFor(() => expect(loaded).toHaveBeenCalledOnce());
  const body = JSON.parse(fetch.mock.calls[1][1].body);
  expect(body.upload_handle).toBe("handle");
  expect(body.path).toBeUndefined();
});
