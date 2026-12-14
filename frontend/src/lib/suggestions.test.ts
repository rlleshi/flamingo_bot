import { describe, expect, it } from "vitest";

import { FEATURED_SUGGESTION, selectSuggestions, suggestionBank } from "./suggestions";

const pool = suggestionBank.filter((entry) => entry.id !== FEATURED_SUGGESTION);

describe("suggested questions", () => {
  it("contains twenty distinct bilingual questions with compact labels", () => {
    expect(suggestionBank).toHaveLength(20);
    expect(new Set(suggestionBank.map((entry) => entry.id)).size).toBe(20);
    for (const entry of suggestionBank) {
      for (const locale of ["sq", "en"] as const) {
        expect(entry[locale].label.length).toBeLessThanOrEqual(32);
        expect(entry[locale].question.length).toBeGreaterThanOrEqual(entry[locale].label.length);
      }
      expect(entry.en.question).toMatch(/Answer in English\.$/);
    }
  });

  it("draws four distinct prompts without fetching or generating them", () => {
    const picked = selectSuggestions("sq", () => 0);
    expect(picked).toHaveLength(4);
    expect(picked.map((entry) => entry.id)).toEqual(["amnesty_report", "movement", "diaspora", "pulsi"]);
  });

  it("can draw the last entry, including the detained-relative question", () => {
    const picked = selectSuggestions("sq", () => 0.999);
    expect(picked.map((entry) => entry.id)).toContain("detained_relative");
    expect(picked[0].id).not.toBe(picked[1].id);
  });

  it.each(["sq", "en"])("can draw both recent-event questions in %s", (locale) => {
    const dayIndex = pool.findIndex((entry) => entry.id === "protest_day_140");
    const policeIndex = pool.findIndex((entry) => entry.id === "police_response");
    const draws = [(dayIndex + 0.5) / pool.length, (policeIndex - 1 + 0.5) / (pool.length - 1)];
    const picked = selectSuggestions(locale, () => draws.shift() ?? 0);
    expect(picked.slice(1, 3).map((entry) => entry.id)).toEqual(["protest_day_140", "police_response"]);
    expect(picked.slice(1, 3).map((entry) => entry.label)).toEqual(
      locale === "sq"
        ? ["Çfarë ndodhi më 17 tetor?", "Si reagoi policia?"]
        : ["What happened on 17 October?", "How did police respond?"],
    );
  });

  it.each(pool)("can draw $id in both languages", (entry) => {
    const draw = (pool.indexOf(entry) + 0.5) / pool.length;
    for (const locale of ["sq", "en"] as const) {
      const picked = selectSuggestions(locale, () => draw);
      expect(picked).toHaveLength(4);
      expect(picked[1]).toEqual({ id: entry.id, ...entry[locale] });
      expect(new Set(picked.map((suggestion) => suggestion.id)).size).toBe(4);
    }
  });

  it.each([0, 0.3, 0.999])("shows the featured Amnesty report first and only once (draw %s)", (draw) => {
    for (const locale of ["sq", "en"] as const) {
      const picked = selectSuggestions(locale, () => draw);
      expect(picked[0].id).toBe("amnesty_report");
      expect(picked.filter((suggestion) => suggestion.id === "amnesty_report")).toHaveLength(1);
    }
    expect(selectSuggestions("sq", () => 0)[0].label).toBe("Raporti i Amnesty International?");
    expect(selectSuggestions("en", () => 0)[0].question).toContain("10 December 2026");
  });

  it("uses English on English pages and Albanian otherwise", () => {
    const english = selectSuggestions("en-US", () => 0);
    expect(english[1].label).toBe("Flamingo Revolution?");
    expect(english[1].question).toContain("Answer in English.");
    expect(selectSuggestions("sq-AL", () => 0)[1].label).toBe("Revolucioni Flamingo?");
    expect(selectSuggestions("", () => 0)[1].label).toBe("Revolucioni Flamingo?");
  });

  it("keeps the short protest label but sends the clarified question", () => {
    const entry = suggestionBank.find((suggestion) => suggestion.id === "why_protesting");
    expect(entry?.sq.label).toBe("Pse protestojnë shqiptarët?");
    expect(entry?.sq.question).toBe("Pse protestojnë shqiptarët me Revolucionin Flamingo?");
  });

  it("preserves the tested event dates and day number in the submitted questions", () => {
    const day = suggestionBank.find((entry) => entry.id === "protest_day_140");
    expect(day?.sq.question).toBe("Çfarë ndodhi në ditën 140 të protestës, më 17 tetor 2026?");
    expect(day?.en.question).toBe(
      "What happened on protest day 140, 17 October 2026? Answer in English.",
    );

    const police = suggestionBank.find((entry) => entry.id === "police_response");
    expect(police?.sq.question).toBe(
      "Çfarë raportojnë burimet për veprimet e policisë gjatë protestave në Tiranë më 13–17 tetor 2026?",
    );
    expect(police?.en.question).toBe(
      "What do sources report about police actions during the Tirana protests on 13–17 October 2026? Answer in English.",
    );
  });

  it.each([
    "protest_safety",
    "free_legal_help",
    "arrest_rights",
    "protest_preparation",
    "document_abuses",
    "detained_relative",
  ])("keeps Albanian context in the full %s question", (id) => {
    const entry = suggestionBank.find((suggestion) => suggestion.id === id);
    expect(entry?.sq.question).toMatch(/Shqipëri|shqiptar/);
    expect(entry?.en.question).toMatch(/Albania(?:n)?/);
  });

  it("directs legal-help questions to the contact page rather than requesting phone numbers", () => {
    const entry = suggestionBank.find((suggestion) => suggestion.id === "free_legal_help");
    expect(entry?.sq.question).toContain("Më drejto te kontaktet");
    expect(entry?.en.question).toContain("Link to the contacts");
    for (const locale of ["sq", "en"] as const) {
      expect(entry?.[locale].question).toContain("https://www.diaspora-zbarkon.com/siguria/");
    }
  });

  it("asks about arrest rights without prescribing a name-only identification rule", () => {
    const entry = suggestionBank.find((suggestion) => suggestion.id === "arrest_rights");
    expect(entry?.sq.question).toContain("identifikimin, heshtjen dhe ndihmën e avokatit");
    expect(entry?.en.question).toContain(
      "identification requirements, remaining silent, and access to a lawyer",
    );
  });
});
