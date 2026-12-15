// Static hosts and `astro dev` have no live Jev server; `jev-dna serve` answers this route itself.
export const GET = () => Response.json({ live: false });
