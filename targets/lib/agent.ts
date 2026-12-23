// What the agent targets share: a scripted session, run by a command-line agent.
//
// A text turn, then a tool call that the agent executes (it has to leave a file behind and send
// its output back), then the final answer, which the mock's default makes `ok`.

import { execFile } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { assert, url } from "./cases.ts";

export const PROOF = "proof-of-run";
export const COMMAND = `echo ${PROOF} > proof.txt && cat proof.txt`;
export const FINAL = "ok";

export async function spawn(
  command: string,
  args: string[],
  env: Record<string, string>,
  workdir: string,
): Promise<{ status: number; stdout: string; stderr: string }> {
  return new Promise((resolve) => {
    const child = execFile(
      command,
      args,
      { cwd: workdir, env: { ...process.env, ...env } as NodeJS.ProcessEnv, timeout: 180_000 },
      (error, stdout, stderr) => {
        const status = error ? (typeof error.code === "number" ? error.code : 1) : 0;
        resolve({ status, stdout, stderr });
      },
    );
    child.stdin?.end();
  });
}

export function workdir(): string {
  return mkdtempSync(join(process.env.HOME!, "work-"));
}

/** The entries of the mock's log with a tag. */
export async function logged(tag: string): Promise<any[]> {
  const answer = await fetch(`${url}/stuntllm/requests?tag=${tag}`);
  return ((await answer.json()) as { requests: any[] }).requests;
}

export async function allLogged(): Promise<any[]> {
  const answer = await fetch(`${url}/stuntllm/requests`);
  return ((await answer.json()) as { requests: any[] }).requests;
}

export function ran(dir: string): void {
  const proof = join(dir, "proof.txt");
  assert(existsSync(proof), "the agent did not execute the scripted command");
  assert.equal(readFileSync(proof, "utf8").trim(), PROOF);
}
