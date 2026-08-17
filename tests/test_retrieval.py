import unittest

from rag3gpp.context import ContextAssembler
from rag3gpp.models import Chunk
from rag3gpp.query import (
    QueryUnderstanding,
    architecture_scope_adjustment,
    classify_query,
    constraint_alignment,
    definition_target,
    evidence_scope_adjustment,
    is_broad_architecture_query,
    query_facets,
    requires_cross_spec_evidence,
    query_constraints,
)
from rag3gpp.retrieval import HybridRetriever, RetrievalFilters, clause_family, round_robin_indices


def chunk(identifier, text, release=18, clause="5.1", spec="23.501", parent=None, title="Registration"):
    return Chunk(identifier, text, spec, "Architecture", release, f"{release}.1.0", clause, title, parent)


class QueryTests(unittest.TestCase):
    def test_release_acronym_and_spec_detection(self):
        plan = QueryUnderstanding({"AMF": "Access and Mobility Management Function"}, {17, 18}).understand("In TS 23.501 Rel-17 what does AMF do?")
        self.assertEqual(plan.release, 17)
        self.assertEqual(plan.spec_number, "23.501")
        self.assertIn("Access and Mobility", plan.expanded)
        self.assertFalse(plan.release_assumed)

    def test_latest_release_is_explicit_assumption(self):
        plan = QueryUnderstanding({}, {16, 18}).understand("What is registration?")
        self.assertEqual(plan.release, 18)
        self.assertTrue(plan.release_assumed)

    def test_query_intent_and_contrastive_constraints(self):
        query = "LBO roaming architecture with trusted non-3GPP access using a different PLMN"
        self.assertEqual(classify_query(query), "architecture")
        self.assertEqual(set(query_constraints(query)), {"lbo", "roaming", "trusted", "different"})
        coverage, contradiction = constraint_alignment(query, "same PLMN untrusted LBO roaming architecture")
        self.assertLess(coverage, 1.0)
        self.assertTrue(contradiction)

    def test_malformed_composite_mapping_is_repaired_before_expansion(self):
        plan = QueryUnderstanding({"5G": "VN\t5G Virtual Network"}, {18}).understand("define 5G system")
        self.assertNotIn("5G Virtual Network", plan.expanded)
        self.assertEqual(definition_target(plan.original), "5g system")

    def test_short_5g_definition_resolves_to_official_5g_system_term(self):
        self.assertEqual(definition_target("what is 5g?"), "5g system")
        self.assertEqual(definition_target("define 5GS"), "5g system")

    def test_composite_query_expansion_suppresses_nested_shorter_key(self):
        glossary = {"NF": "Network Function", "UAS NF": "Uncrewed Aerial System Network Function"}
        plan = QueryUnderstanding(glossary, {18}).understand("what is UAS NF")
        self.assertIn("UAS NF (Uncrewed Aerial System Network Function)", plan.expanded)
        self.assertNotIn(" NF (Network Function)", plan.expanded)

    def test_definition_variants_comparison_count_and_multi_release(self):
        for query in ("What does AMF mean?", "What does AMF mean in 5G?", "Explain AMF", "Please define AMF", "AMF definition", "What is AMF in 5G?", "What\u2019s AMF?", "what si AMF?"):
            with self.subTest(query=query):
                self.assertEqual(definition_target(query), "amf")
                self.assertEqual(classify_query(query), "definition")
        self.assertEqual(classify_query("What is specified about AMF registration?"), "fact")
        self.assertEqual(classify_query("What's specified about AMF registration?"), "fact")
        self.assertEqual(classify_query("Explain the registration procedure"), "procedure")
        self.assertEqual(classify_query("Explain the roaming architecture"), "architecture")
        self.assertEqual(classify_query("What are the differences between Rel-17 and Rel-18 architecture?"), "comparison")
        self.assertEqual(classify_query("How many AMFs are used?"), "fact")
        plan = QueryUnderstanding({}, {17, 18}).understand("Compare Rel-17 and Rel-18 registration")
        self.assertIsNone(plan.release)
        self.assertEqual(plan.requested_releases, (17, 18))
        with self.assertRaises(ValueError):
            QueryUnderstanding({}, {18}).understand("What changed in Rel-19?")

    def test_source_and_target_are_not_implicit_scenario_constraints(self):
        self.assertEqual(query_constraints("What are source and target identifiers?"), [])
        self.assertIn("non-roaming", query_constraints("Explain non roaming access"))
        self.assertIn("trusted", query_constraints("Explain trusted non\u20113GPP access"))

    def test_broad_architecture_query_gets_deterministic_retrieval_facets(self):
        query = "What is non-roaming architecture?"
        plan = QueryUnderstanding({}, {18}).understand(query)
        self.assertTrue(is_broad_architecture_query(query))
        self.assertEqual(len(plan.subqueries), 4)
        self.assertTrue(any("reference architecture overview" in value for value in plan.subqueries))
        self.assertTrue(any("reference points interfaces" in value for value in plan.subqueries))
        narrow = QueryUnderstanding({}, {18}).understand(
            "Non-roaming architecture for concurrent access using a single PDU Session"
        )
        self.assertFalse(is_broad_architecture_query(narrow.original))
        self.assertEqual(len(narrow.subqueries), 1)

    def test_architecture_scope_prefers_base_over_unrequested_variant_and_note(self):
        query = "What is non-roaming architecture?"
        base = architecture_scope_adjustment(
            query,
            "Figure 4.2.3-1 depicts the non-roaming reference architecture. Service-based interfaces are used within the Control Plane.",
            "Non-roaming reference architecture",
            "figure",
        )
        variant = architecture_scope_adjustment(
            query,
            "Applying Non-Roaming architecture for concurrent access to local and central data networks using a single PDU Session.",
            "Non-roaming reference architecture",
            "figure",
        )
        note = architecture_scope_adjustment(
            query, "NOTE: The PCF is not depicted.", "Non-roaming reference architecture", "text"
        )
        self.assertGreater(base, variant)
        self.assertLess(variant, -0.25)
        self.assertLess(note, -0.25)

    def test_round_robin_merge_preserves_facet_heads(self):
        self.assertEqual(round_robin_indices([[1, 2, 3], [4, 2, 5], [], [6]], 5), [1, 4, 6, 2, 3])

    def test_unrequested_variants_notes_and_bare_captions_are_penalized(self):
        query = "Explain the registration procedure"
        base = evidence_scope_adjustment(query, "The procedure is initiated by the UE.", "General", "text", "procedure")
        special = evidence_scope_adjustment(query, "Registration via untrusted non-3GPP access.", "Registration procedure for untrusted non-3GPP access", "text", "procedure")
        abnormal = evidence_scope_adjustment(query, "Lower layer failure.", "Abnormal cases in the UE", "text", "procedure")
        periodic = evidence_scope_adjustment(query, "This procedure is used for mobility and periodic registration update.", "General", "text", "procedure")
        caption = evidence_scope_adjustment("What is the architecture?", "Figure 4.2.3-1: Architecture", "Architecture", "figure", "architecture")
        self.assertGreater(base, special)
        self.assertGreater(base, abnormal)
        self.assertGreater(base, periodic)
        self.assertLess(caption, 0)

    def test_definition_list_and_procedure_facets_are_deterministic(self):
        definition = query_facets("what is 5g?", "definition", original="what is 5g?")
        procedure = query_facets("Explain the registration procedure", "procedure")
        listing = query_facets("List registration messages", "list")
        self.assertIn("5g system: definition", definition)
        self.assertEqual(len(procedure), 4)
        self.assertTrue(any("initiation trigger request" in value for value in procedure))
        self.assertEqual(len(listing), 3)
        self.assertTrue(requires_cross_spec_evidence("Explain the end-to-end registration flow across specifications"))
        self.assertFalse(requires_cross_spec_evidence("Explain the registration procedure"))


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            chunk("a", "The AMF handles the Registration Request from the UE.", 18, "5.1"),
            chunk("b", "The SMF manages PDU sessions.", 18, "5.2"),
            chunk("c", "The AMF receives an Attach Request.", 16, "5.1"),
        ]

    def test_hybrid_search_and_release_filter(self):
        retriever = HybridRetriever(self.chunks, {"AMF": "Access and Mobility Management Function"})
        plan, results = retriever.search("What handles Registration Request in Rel-18?", top_k=2)
        self.assertEqual(plan.release, 18)
        self.assertEqual(results[0].chunk.id, "a")
        self.assertTrue(all(r.chunk.release == 18 for r in results))
        self.assertGreater(results[0].fusion_score, 0)
        self.assertGreater(results[0].rerank_score, 0)

    def test_context_expansion_and_deduplication(self):
        parent = chunk("p", "Registration overview.", 18, "5")
        child = chunk("d", "The UE sends Registration Request.", 18, "5.1", parent="parent-key")
        retriever = HybridRetriever([parent, child])
        _, results = retriever.search("UE Registration Request", RetrievalFilters(release=18), top_k=1)
        blocks = ContextAssembler([parent, child]).assemble(results)
        self.assertIn("Registration overview", blocks[0].text)

    def test_cross_release_near_duplicates_are_preserved(self):
        old = chunk("old", "The UE sends a Registration Request.", 17)
        new = chunk("new", "The UE sends a Registration Request.", 18)
        results = [
            __import__("rag3gpp.models", fromlist=["RetrievalResult"]).RetrievalResult(old, rerank_score=1),
            __import__("rag3gpp.models", fromlist=["RetrievalResult"]).RetrievalResult(new, rerank_score=1),
        ]
        blocks = ContextAssembler([old, new]).assemble(results)
        self.assertEqual({block.chunk.release for block in blocks}, {17, 18})

    def test_exact_defined_term_outranks_neighboring_definition(self):
        system = chunk("system", "5G System: 3GPP system consisting of 5G Access Network, 5G Core Network and UE.", clause="3.1", title="Definitions")
        virtual = chunk("virtual", "5G LAN-Virtual Network: A virtual network over the 5G system.", clause="3.1", title="Definitions")
        _, results = HybridRetriever([virtual, system], {"5G": "VN\t5G Virtual Network"}).search("define 5G system", top_k=2)
        self.assertEqual(results[0].chunk.id, "system")

    def test_broad_architecture_retrieval_outranks_specific_variant(self):
        chunks = [
            chunk("base", "Figure 4.2.3-1 depicts the non-roaming reference architecture. Service-based interfaces are used within the Control Plane.", clause="4.2.3", title="Non-roaming reference architecture"),
            chunk("points", "Figure 4.2.3-2 depicts the non-roaming 5G System architecture using reference point representation showing how various network functions interact.", clause="4.2.3", title="Non-roaming reference architecture"),
            chunk("special", "Figure 4.2.3-4 applies the non-roaming architecture to concurrent access to local and central data networks using a single PDU Session.", clause="4.2.3", title="Non-roaming reference architecture"),
            chunk("note", "NOTE: The PCF is not depicted in the architecture diagram.", clause="4.2.3", title="Non-roaming reference architecture"),
        ]
        plan, results = HybridRetriever(chunks).search("What is non-roaming architecture?", top_k=3)
        self.assertEqual(plan.intent, "architecture")
        self.assertIn(results[0].chunk.id, {"base", "points"})
        self.assertNotEqual(results[0].chunk.id, "special")

    def test_short_5g_query_outranks_neighboring_definition(self):
        system = chunk("system", "5G System: 3GPP system consisting of 5G Access Network, 5G Core Network and UE.", clause="3.1", title="Definitions")
        virtual = chunk("virtual", "5G LAN-Virtual Network: A virtual network over the 5G system.", clause="3.1", title="Definitions")
        _, results = HybridRetriever([virtual, system]).search("what is 5g?", top_k=2)
        self.assertEqual(results[0].chunk.id, "system")

    def test_contents_result_is_excluded_in_favour_of_normative_clause(self):
        toc = chunk("toc", "4.4.8.4\tArchitecture to support IETF Deterministic Networking\t91", clause="0", title="Front matter")
        normative = chunk("detnet", "The 5G System is integrated with the Deterministic Network as a logical DetNet transit router.", clause="4.4.8.4", title="Architecture to support IETF Deterministic Networking")
        _, results = HybridRetriever([toc, normative]).search("Architecture to support IETF Deterministic Networking", top_k=2)
        self.assertEqual([result.chunk.id for result in results], ["detnet"])

    def test_figure_caption_is_not_used_as_answer_evidence(self):
        caption = Chunk("figure", "Figure 4.4.8.4-1: 5GS Architecture to support IETF Deterministic Networking", "23.501", "Architecture", 18, "18.12.0", "4.4.8.4", "Architecture to support IETF Deterministic Networking", None, "figure")
        normative = chunk("detnet", "The 5G System is integrated with the Deterministic Network as a logical DetNet transit router.", clause="4.4.8.4", title="Architecture to support IETF Deterministic Networking")
        _, results = HybridRetriever([caption, normative]).search("What role does the 5G System play in DetNet?", top_k=2)
        self.assertEqual([result.chunk.id for result in results], ["detnet"])

    def test_figure_caption_is_available_for_architecture_question(self):
        caption = Chunk("figure", "Figure 4.4.8.4-1: 5GS Architecture to support IETF Deterministic Networking", "23.501", "Architecture", 18, "18.12.0", "4.4.8.4", "Architecture to support IETF Deterministic Networking", None, "figure")
        normative = chunk("detnet", "The 5G System acts as a logical DetNet transit router.", clause="4.4.8.4", title="Architecture to support IETF Deterministic Networking")
        _, results = HybridRetriever([caption, normative]).search("Architecture to support IETF Deterministic Networking", top_k=2)
        self.assertIn("figure", [result.chunk.id for result in results])

    def test_latest_release_is_resolved_within_selected_specification(self):
        chunks = [
            chunk("new-global", "A current architecture statement.", release=18, spec="23.501"),
            chunk("latest-ngap", "The NGAP procedure uses this message.", release=17, spec="38.413"),
            chunk("old-ngap", "An older NGAP procedure uses this message.", release=16, spec="38.413"),
        ]
        plan, results = HybridRetriever(chunks).search(
            "Which NGAP message is used?",
            RetrievalFilters(spec_number="38.413"),
            top_k=3,
        )
        self.assertEqual(plan.release, 17)
        self.assertTrue(plan.release_assumed)
        self.assertTrue(results)
        self.assertTrue(all(item.chunk.spec_number == "38.413" and item.chunk.release == 17 for item in results))

    def test_explicit_cross_spec_query_preserves_multiple_specifications(self):
        chunks = [
            chunk("architecture", "The registration procedure is controlled by the AMF.", spec="23.501"),
            chunk("architecture-2", "The AMF manages registration state for the UE.", spec="23.501"),
            chunk("protocol", "The UE sends the Registration Request message to initiate registration.", spec="24.501"),
        ]
        _, results = HybridRetriever(chunks).search(
            "Explain the end-to-end registration procedure across specifications",
            top_k=3,
        )
        self.assertEqual({item.chunk.spec_number for item in results}, {"23.501", "24.501"})

    def test_broad_procedure_prefers_base_family_over_non3gpp_variant(self):
        chunks = [
            chunk("special", "The signalling flow shows a registration procedure via untrusted non-3GPP access.", spec="23.502", clause="4.12.2.2", title="Registration procedure for untrusted non-3GPP access"),
            chunk("general", "The registration procedure is always initiated by the UE.", spec="24.501", clause="5.5.1.1", title="General"),
            chunk("initial", "The UE sends a REGISTRATION REQUEST to initiate initial registration.", spec="24.501", clause="5.5.1.2.2", title="Initial registration initiation"),
            chunk("accepted", "The network sends REGISTRATION ACCEPT and the UE completes registration.", spec="24.501", clause="5.5.1.2.4", title="Initial registration accepted by the network"),
        ]
        _, results = HybridRetriever(chunks).search("Explain the registration procedure", top_k=4)
        self.assertEqual(results[0].chunk.spec_number, "24.501")
        self.assertTrue(all(0.0 <= item.rerank_score <= 1.0 for item in results))
        self.assertEqual(clause_family(results[0].chunk, "Explain the registration procedure", "procedure")[2], "5.5.1")


if __name__ == "__main__":
    unittest.main()
