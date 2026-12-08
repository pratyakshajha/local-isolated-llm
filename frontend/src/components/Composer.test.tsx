import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Composer } from "./Composer";

const props = {
  disabled: false,
  isGenerating: false,
  isCancelling: false,
  onSend: () => true,
  onStop: () => {}
};

function attachButtonTag(supportsImages: boolean, supportsAudio = false) {
  const html = renderToStaticMarkup(
    <Composer {...props} supportsImages={supportsImages} supportsAudio={supportsAudio} />
  );
  return html.match(/<button[^>]*aria-label="Attach file"[^>]*>/)?.[0] ?? "";
}

describe("Composer attachments", () => {
  it("disables attaching when the active model accepts neither images nor audio", () => {
    expect(attachButtonTag(false, false)).toContain("disabled");
  });

  it("enables attaching when the active model accepts images", () => {
    expect(attachButtonTag(true)).not.toContain("disabled");
  });

  it("enables attaching when the active model accepts audio", () => {
    expect(attachButtonTag(false, true)).not.toContain("disabled");
  });
});
