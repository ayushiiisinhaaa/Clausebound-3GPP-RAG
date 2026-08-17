import unittest

from rag3gpp.context import ContextBlock
from rag3gpp.gating import ConfidenceGate
from rag3gpp.generation import ExtractiveGenerator, GroundedGenerator, ResponsesAPIGenerator, SYSTEM_PROMPT
from rag3gpp.models import Chunk, ClaimVerdict, RetrievalResult
from rag3gpp.pipeline import RAGPipeline
from rag3gpp.verification import GroundednessVerifier, VerificationResult


CHUNK = Chunk("a", "The AMF handles the Registration Request from the UE.", "23.501", "Architecture", 18, "18.1.0", "5.1", "Registration", None)
BLOCK = ContextBlock(CHUNK.citation, CHUNK.text, [CHUNK.id], CHUNK)


class GenerationTests(unittest.TestCase):
    def test_prompt_forbids_parametric_fallback_and_forces_citations(self):
        prompt = GroundedGenerator().build_prompt("What handles registration?", [BLOCK])
        self.assertIn("Use ONLY", prompt)
        self.assertIn("Every factual sentence MUST", prompt)
        self.assertIn(CHUNK.citation, prompt)

    def test_extractive_generation_is_cited(self):
        answer = GroundedGenerator().generate("What handles Registration Request?", [BLOCK])
        self.assertIn(CHUNK.citation, answer)

    def test_table_header_is_context_but_not_returned_as_an_answer(self):
        table = Chunk(
            "table", "Reference point | Connects\nN1 | UE and AMF",
            "23.501", "Architecture", 18, "18.1.0", "4.2", "Reference points", None, "table",
        )
        block = ContextBlock(table.citation, table.text, [table.id], table)
        answer = ExtractiveGenerator().answer("What does N1 connect?", [block])
        self.assertIn("N1 | UE and AMF", answer)
        self.assertNotIn("Reference point | Connects", answer)

    def test_procedure_boilerplate_is_not_returned_as_an_answer(self):
        chunk = Chunk(
            "procedure",
            "All the details of a registration procedure, including interactions with UDM, etc.\n"
            "The signalling flow does not show all the details of a registration procedure.",
            "23.502", "Procedures", 18, "18.1.0", "4.2", "Registration procedure", None,
        )
        block = ContextBlock(chunk.citation, chunk.text, [chunk.id], chunk)
        self.assertEqual(
            ExtractiveGenerator().answer("Explain the registration procedure", [block]),
            "INSUFFICIENT_GROUNDING",
        )

    def test_broad_registration_returns_stages_not_special_cases(self):
        chunks = [
            Chunk("start", "The registration procedure is always initiated by the UE by sending a REGISTRATION REQUEST message.", "24.501", "NAS", 18, "18.1.0", "5.5.1.1", "General", None),
            Chunk("middle", "The network may initiate authentication and security mode control during the registration procedure.", "24.501", "NAS", 18, "18.1.0", "5.5.1.2.3", "5GMM common procedure initiation", None),
            Chunk("finish", "The network sends REGISTRATION ACCEPT and the UE sends REGISTRATION COMPLETE.", "24.501", "NAS", 18, "18.1.0", "5.5.1.2.4", "Initial registration accepted by the network", None),
            Chunk("special", "For emergency registration, authentication may be skipped.", "24.501", "NAS", 18, "18.1.0", "5.5.1.2.3", "Emergency registration", None),
            Chunk("reroute", "Registration with AMF re-allocation reroutes the request to another AMF.", "23.502", "Procedures", 18, "18.1.0", "4.2.2.2.3", "Registration with AMF re-allocation", None),
        ]
        blocks = [ContextBlock(item.citation, item.text, [item.id], item) for item in chunks]
        answer = ExtractiveGenerator().answer("Explain the registration procedure", blocks)
        self.assertIn("REGISTRATION REQUEST", answer)
        self.assertIn("authentication", answer)
        self.assertIn("REGISTRATION COMPLETE", answer)
        self.assertNotIn("emergency", answer)
        self.assertNotIn("re-allocation", answer)

    def test_responses_api_adapter_and_nested_output(self):
        seen = {}
        def transport(payload):
            seen.update(payload)
            return {"output": [{"type": "message", "content": [{"type": "output_text", "text": f"Supported. {CHUNK.citation}"}]}]}
        provider = ResponsesAPIGenerator("test-model", "test-key", transport=transport)
        answer = provider.generate("locked prompt", temperature=0.1)
        self.assertEqual(seen["model"], "test-model")
        self.assertEqual(seen["temperature"], 0.1)
        self.assertIn(CHUNK.citation, answer)

    def test_list_question_returns_items_not_introductory_fragment(self):
        chunks = [
            Chunk("intro", "The description of the reference points specific for the non-3GPP access:", "23.501", "Architecture", 18, "18.1.0", "4.2.8.3.1", "Overview", None),
            Chunk("y1", "Y1\tReference point between the UE and untrusted non-3GPP access (e.g. WLAN). This is outside 3GPP scope.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.3.1", "Overview", None),
            Chunk("y2", "Y2\tReference point between untrusted non-3GPP access and the N3IWF.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.3.1", "Overview", None),
            Chunk("nwu", "NWu\tReference point between the UE and N3IWF.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.3.1", "Overview", None),
        ]
        blocks = [ContextBlock(item.citation, item.text, [item.id], item) for item in chunks]
        answer = ExtractiveGenerator().answer("What are the reference points for non-3GPP access?", blocks)
        self.assertNotIn("The description of", answer)
        self.assertIn("Y1", answer)
        self.assertIn("e.g. WLAN", answer)
        self.assertIn("Y2", answer)
        self.assertIn("NWu", answer)

    def test_message_start_question_returns_only_the_initiating_message(self):
        chunks = [
            Chunk("reject", "The RRCReject message is used to reject an RRC connection establishment.", "38.331", "RRC", 18, "18.10.0", "6.2.2", "Message definitions", None),
            Chunk("complete", "The RRCSetupComplete message is used to confirm the successful completion of an RRC connection establishment.", "38.331", "RRC", 18, "18.10.0", "6.2.2", "Message definitions", None),
            Chunk("request", "The RRCSetupRequest message is used to request the establishment of an RRC connection.", "38.331", "RRC", 18, "18.10.0", "6.2.2", "Message definitions", None),
        ]
        blocks = [ContextBlock(item.citation, item.text, [item.id], item) for item in chunks]
        answer = ExtractiveGenerator().answer("Which message starts RRC connection establishment?", blocks)
        self.assertIn("RRCSetupRequest", answer)
        self.assertNotIn("RRCReject", answer)
        self.assertNotIn("RRCSetupComplete", answer)


class VerificationTests(unittest.TestCase):
    def test_uncited_and_unsupported_claims_are_stripped(self):
        answer = f"The AMF handles the Registration Request from the UE. {CHUNK.citation}\nThe SMF is always involved.\nMars handles registration. {CHUNK.citation}"
        result = GroundednessVerifier().verify(answer, [BLOCK])
        self.assertIn("AMF handles", result.text)
        self.assertNotIn("SMF", result.text)
        self.assertNotIn("Mars", result.text)
        self.assertEqual(sum(v.entailed for v in result.verdicts), 1)

    def test_duplicate_verified_claims_are_returned_once(self):
        line = f"The AMF handles the Registration Request from the UE. {CHUNK.citation}"
        result = GroundednessVerifier().verify(f"{line}\n{line}", [BLOCK])
        self.assertEqual(result.text.count("AMF handles"), 1)
        self.assertEqual(len(result.verdicts), 1)

    def test_front_matter_citation_is_rejected_even_when_text_matches(self):
        toc = Chunk("toc", "4.4.8.4\tArchitecture to support IETF Deterministic Networking\t91", "23.501", "Architecture", 18, "18.12.0", "0", "Front matter", None)
        block = ContextBlock(toc.citation, toc.text, [toc.id], toc)
        result = GroundednessVerifier().verify(f"{toc.text} {toc.citation}", [block])
        self.assertFalse(result.verdicts[0].entailed)
        self.assertIn("non-substantive", result.verdicts[0].reason)

    def test_figure_caption_citation_is_rejected(self):
        figure = Chunk("figure", "Figure 4.4.8.4-1: 5GS Architecture to support IETF Deterministic Networking", "23.501", "Architecture", 18, "18.12.0", "4.4.8.4", "DetNet", None, "figure")
        block = ContextBlock(figure.citation, figure.text, [figure.id], figure)
        result = GroundednessVerifier().verify(f"{figure.text} {figure.citation}", [block])
        self.assertFalse(result.verdicts[0].entailed)

    def test_duplicate_citation_checks_all_evidence_blocks(self):
        distractor = Chunk("b", "The SMF manages PDU sessions.", "23.501", "Architecture", 18, "18.1.0", "5.1", "Registration", None)
        distractor_block = ContextBlock(distractor.citation, distractor.text, [distractor.id], distractor)
        answer = f"The AMF handles the Registration Request from the UE. {CHUNK.citation}"
        result = GroundednessVerifier().verify(answer, [BLOCK, distractor_block])
        self.assertTrue(result.verdicts[0].entailed)

    def test_every_attached_citation_must_independently_support_claim(self):
        wrong = Chunk("wrong", "The SMF manages PDU sessions.", "23.501", "Architecture", 18, "18.1.0", "5.2", "Sessions", None)
        wrong_block = ContextBlock(wrong.citation, wrong.text, [wrong.id], wrong)
        answer = f"The AMF handles the Registration Request from the UE. {CHUNK.citation} {wrong.citation}"
        result = GroundednessVerifier().verify(answer, [BLOCK, wrong_block])
        self.assertFalse(result.verdicts[0].entailed)

    def test_lowercase_clause_suffix_citation_is_accepted(self):
        chunk = Chunk("suffix", "The UE sends a capability indication.", "23.501", "Architecture", 18, "18.1.0", "4.2.5a", "Capabilities", None)
        block = ContextBlock(chunk.citation, chunk.text, [chunk.id], chunk)
        result = GroundednessVerifier().verify(f"{chunk.text} {chunk.citation}", [block])
        self.assertTrue(result.verdicts[0].entailed)
        self.assertEqual(result.verdicts[0].evidence_chunk_ids, ["suffix"])

    def test_verification_uses_focused_chunk_before_expanded_context(self):
        class ExactPremiseJudge:
            def entails(self, claim, evidence):
                matched = claim == evidence
                return matched, 1.0 if matched else 0.0, "exact premise"

        expanded = ContextBlock(CHUNK.citation, CHUNK.text + "\n" + ("Unrelated parent context. " * 200), [CHUNK.id], CHUNK)
        answer = f"{CHUNK.text} {CHUNK.citation}"
        result = GroundednessVerifier(ExactPremiseJudge()).verify(answer, [expanded])
        self.assertTrue(result.verdicts[0].entailed)

    def test_verbatim_source_span_passes_before_probabilistic_nli(self):
        class RejectingJudge:
            def entails(self, claim, evidence):
                return False, 0.0, "rejected"

        answer = f"{CHUNK.text} {CHUNK.citation}"
        result = GroundednessVerifier(RejectingJudge()).verify(answer, [BLOCK])
        self.assertTrue(result.verdicts[0].entailed)
        self.assertEqual(result.verdicts[0].reason, "verbatim source match")


class GateAndPipelineTests(unittest.TestCase):
    def test_broad_architecture_requires_multiple_supported_aspects(self):
        result = VerificationResult(
            "The architecture uses control-plane interfaces.",
            [ClaimVerdict(
                "The architecture uses control-plane interfaces.",
                [CHUNK.citation],
                True,
                1.0,
            )],
            1.0,
        )
        decision = ConfidenceGate().answer_decision(
            "What is non-roaming architecture?",
            result,
            "architecture",
            semantic_relevance=1.0,
        )
        self.assertFalse(decision.allowed)
        self.assertIn("multiple supported aspects", decision.reason)

    def test_explicit_cross_spec_question_requires_two_cited_specs(self):
        result = VerificationResult(
            "The UE sends a Registration Request.",
            [ClaimVerdict(
                "The UE sends a Registration Request.",
                [CHUNK.citation],
                True,
                1.0,
            )],
            1.0,
        )
        decision = ConfidenceGate().answer_decision(
            "Explain the end-to-end registration flow across specifications",
            result,
            "procedure",
            semantic_relevance=1.0,
        )
        self.assertFalse(decision.allowed)
        self.assertIn("at least two specifications", decision.reason)

    def test_end_to_end_procedure_requires_verified_terminal_outcome(self):
        first = ClaimVerdict(
            "The UE initiates registration by sending a Registration Request.",
            ["[TS 24.501 §5.5, Rel-18]"],
            True,
            1.0,
        )
        second = ClaimVerdict(
            "The AMF then performs authentication during registration.",
            ["[TS 23.502 §4.2, Rel-18]"],
            True,
            1.0,
        )
        result = VerificationResult("\n".join([first.claim, second.claim]), [first, second], 1.0)
        decision = ConfidenceGate().answer_decision(
            "Explain the end-to-end registration procedure across specifications",
            result,
            "procedure",
            semantic_relevance=1.0,
        )
        self.assertFalse(decision.allowed)
        self.assertIn("outcome evidence", decision.reason)

    def test_low_retrieval_score_refuses(self):
        result = RetrievalResult(CHUNK, rerank_score=0.1)
        self.assertFalse(ConfidenceGate().retrieval_decision([result]).allowed)

    def test_semantic_answer_relevance_can_bridge_paraphrase_but_not_low_score(self):
        verified = __import__("rag3gpp.verification", fromlist=["VerificationResult"]).VerificationResult(
            "The UE transmits RRCSetupRequest.",
            [__import__("rag3gpp.models", fromlist=["ClaimVerdict"]).ClaimVerdict("The UE transmits RRCSetupRequest.", [CHUNK.citation], True, 1.0)],
            1.0,
        )
        gate = ConfidenceGate()
        self.assertFalse(gate.answer_decision("Which message starts connection establishment?", verified, "procedure", 0.2).allowed)
        self.assertTrue(gate.answer_decision("Which message starts connection establishment?", verified, "procedure", 0.9).allowed)

    def test_semantic_score_cannot_mask_an_unsupported_query_concept(self):
        verified = __import__("rag3gpp.verification", fromlist=["VerificationResult"]).VerificationResult(
            "A Network Slice is defined within a PLMN.",
            [__import__("rag3gpp.models", fromlist=["ClaimVerdict"]).ClaimVerdict("A Network Slice is defined within a PLMN.", [CHUNK.citation], True, 1.0)],
            1.0,
        )
        decision = ConfidenceGate().answer_decision(
            "What weather forecast is defined for network slicing?", verified, "fact", 0.99
        )
        self.assertFalse(decision.allowed)
        self.assertIn("multi-term concept", decision.reason)

    def test_comparison_requires_every_named_release(self):
        from rag3gpp.models import ClaimVerdict
        from rag3gpp.verification import VerificationResult
        only_new = VerificationResult("Updated behavior.", [ClaimVerdict("Updated behavior.", ["[TS 23.501 §5.1, Rel-18]"], True, 1.0)], 1.0)
        gate = ConfidenceGate()
        self.assertFalse(gate.answer_decision("Compare Rel. 17 and Rel-18 registration", only_new, "comparison", 0.9).allowed)
        both = VerificationResult("Changed behavior.", [ClaimVerdict("Changed behavior.", ["[TS 23.501 §5.1, Rel-17]", "[TS 23.501 §5.1, Rel-18]"], True, 1.0)], 1.0)
        self.assertTrue(gate.answer_decision("Compare Rel. 17 and Rel-18 registration", both, "comparison", 0.9).allowed)

    def test_pipeline_returns_citation_or_refusal(self):
        pipeline = RAGPipeline([CHUNK])
        grounded = pipeline.answer("What handles the Registration Request?", release=18)
        self.assertFalse(grounded.refused)
        self.assertIn(CHUNK.citation, grounded.text)
        self.assertIn("retrieval", grounded.diagnostics)
        refused = pipeline.answer("What is the lunar frequency allocation?", release=18)
        self.assertTrue(refused.refused)

    def test_explicit_release_is_not_reported_as_assumed(self):
        answer = RAGPipeline([CHUNK]).answer("What handles Registration Request?", release=18)
        self.assertIsNone(answer.assumed_release)

    def test_release_conflict_is_surfaced_for_comparison(self):
        old = Chunk("old", "The node uses the legacy registration path.", "23.501", "Architecture", 17, "17.1.0", "5.1", "Registration", None)
        new = Chunk("new", "The node uses the updated registration path.", "23.501", "Architecture", 18, "18.1.0", "5.1", "Registration", None)
        answer = RAGPipeline([old, new]).answer("Compare the registration path across releases")
        self.assertTrue(answer.release_conflict)

    def test_reference_point_list_is_complete_enough_to_answer(self):
        chunks = [
            Chunk("intro", "The description of the reference points specific for the non-3GPP access:", "23.501", "Architecture", 18, "18.1.0", "4.2.8.3.1", "Overview", None),
            Chunk("y1", "Y1\tReference point between the UE and untrusted non-3GPP access.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.3.1", "Overview", None),
            Chunk("y2", "Y2\tReference point between untrusted non-3GPP access and the N3IWF.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.3.1", "Overview", None),
            Chunk("nwu", "NWu\tReference point between the UE and N3IWF.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.3.1", "Overview", None),
        ]
        answer = RAGPipeline(chunks).answer("What are the reference points for non-3GPP access?", release=18)
        self.assertFalse(answer.refused)
        self.assertIn("Y1", answer.text)
        self.assertIn("Y2", answer.text)
        self.assertNotIn("The description of", answer.text)
        self.assertEqual({source.id for source in answer.sources}, {"y1", "y2", "nwu"})

    def test_irrelevant_grounded_sentence_is_refused(self):
        chunk = Chunk("slice", "Network slicing enables operators to create logical networks.", "23.501", "Architecture", 18, "18.1.0", "5.15", "Network slicing", None)
        answer = RAGPipeline([chunk]).answer("What weather forecast is defined for network slicing?", release=18)
        self.assertTrue(answer.refused)

    def test_definition_must_match_the_requested_term(self):
        chunks = [
            Chunk("wrong", "5G LAN-Virtual Network: A virtual network over the 5G system.", "23.501", "Architecture", 18, "18.1.0", "3.1", "Definitions", None),
            Chunk("right", "5G System: 3GPP system consisting of 5G Access Network, 5G Core Network and UE.", "23.501", "Architecture", 18, "18.1.0", "3.1", "Definitions", None),
        ]
        answer = RAGPipeline(chunks, {"5G": "VN\t5G Virtual Network"}).answer("define 5G system", release=18)
        self.assertFalse(answer.refused)
        self.assertIn("5G System:", answer.text)
        self.assertNotIn("LAN-Virtual", answer.text)

    def test_short_5g_definition_uses_official_5g_system_term(self):
        chunks = [
            Chunk("wrong", "5G LAN-Virtual Network: A virtual network over the 5G system.", "23.501", "Architecture", 18, "18.1.0", "3.1", "Definitions", None),
            Chunk("right", "5G System: 3GPP system consisting of 5G Access Network, 5G Core Network and UE.", "23.501", "Architecture", 18, "18.1.0", "3.1", "Definitions", None),
        ]
        answer = RAGPipeline(chunks).answer("what is 5g?", release=18)
        self.assertFalse(answer.refused)
        self.assertIn("5G System:", answer.text)
        self.assertNotIn("LAN-Virtual", answer.text)
        alias_answer = RAGPipeline(chunks).answer("define 5GS", release=18)
        self.assertFalse(alias_answer.refused)
        self.assertIn("5G System:", alias_answer.text)

    def test_architecture_answer_respects_different_and_trusted_constraints(self):
        chunks = [
            Chunk("same", "A UE using the same PLMN over both accesses is served by a single AMF.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.1", "General Concepts", None),
            Chunk("gateway", "A trusted non-3GPP access network connects to the 5G Core Network through a TNGF.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.1", "General Concepts", None),
            Chunk("different", "For trusted non-3GPP access using a different PLMN from 3GPP access, the UE is served separately by the two PLMNs. The UE is registered with two separate AMFs.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.1", "General Concepts", None),
            Chunk("interfaces", "Both the N3IWF and the TNGF interface with the 5G Core Network control-plane and user-plane functions via the N2 and N3 interfaces, respectively.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.1", "General Concepts", None),
            Chunk("figure", "Figure 4.2.8.2.2-4: LBO roaming architecture with trusted non-3GPP access using a different PLMN than 3GPP access.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.2.2", "LBO Roaming Architecture", None, "figure"),
            Chunk("wrong-figure", "NOTE: Figure 4.2.8.2.2-3 uses a single AMF.", "23.501", "Architecture", 18, "18.1.0", "4.2.8.2.2", "LBO Roaming Architecture", None),
            Chunk("unrelated", "Trusted WLAN credentials use a realm different from another configured realm.", "23.501", "Architecture", 18, "18.1.0", "5.42", "WLAN credentials", None),
        ]
        query = "LBO roaming architecture with trusted non-3GPP access using a different PLMN than 3GPP access"
        answer = RAGPipeline(chunks).answer(query, release=18)
        self.assertFalse(answer.refused)
        self.assertIn("different PLMN", answer.text)
        self.assertIn("TNGF", answer.text)
        self.assertIn("two separate AMFs", answer.text)
        self.assertIn("N2 and N3", answer.text)
        self.assertNotIn("single AMF", answer.text)

    def test_broad_architecture_caption_only_evidence_refuses(self):
        chunks = [
            Chunk("base", "Figure 4.2.3-1 depicts the non-roaming reference architecture. Service-based interfaces are used within the Control Plane.", "23.501", "Architecture", 18, "18.1.0", "4.2.3", "Non-roaming reference architecture", None, "figure"),
            Chunk("points", "Figure 4.2.3-2 depicts the 5G System architecture in the non-roaming case, using reference point representation showing how various network functions interact with each other.", "23.501", "Architecture", 18, "18.1.0", "4.2.3", "Non-roaming reference architecture", None, "figure"),
            Chunk("caption", "Figure 4.2.3-2: Non-Roaming 5G System Architecture in reference point representation", "23.501", "Architecture", 18, "18.1.0", "4.2.3", "Non-roaming reference architecture", None, "figure"),
            Chunk("special", "Figure 4.2.3-4 applies the non-roaming architecture to concurrent access to local and central data networks using a single PDU Session.", "23.501", "Architecture", 18, "18.1.0", "4.2.3", "Non-roaming reference architecture", None, "figure"),
            Chunk("note", "NOTE: The PCF is not depicted in the architecture diagram.", "23.501", "Architecture", 18, "18.1.0", "4.2.3", "Non-roaming reference architecture", None),
            Chunk("other", "Figure 5.34.2.2-1 depicts the non-roaming architecture with an I-SMF insertion to the PDU Session.", "23.501", "Architecture", 18, "18.1.0", "5.34.2.2", "I-SMF insertion", None, "figure"),
        ]
        answer = RAGPipeline(chunks).answer("What is non-roaming architecture?", release=18)
        self.assertTrue(answer.refused)
        self.assertIn("diagram topology", answer.reason)
        self.assertNotIn("concurrent access", answer.text)
        self.assertNotIn("NOTE", answer.text)
        self.assertNotIn("PCF is not depicted", answer.text)
        self.assertNotIn("I-SMF insertion", answer.text)
        self.assertNotIn("Figure 4.2.3-2:", answer.text)
        self.assertNotIn("configured realm", answer.text)

    def test_broad_architecture_passes_with_explicit_topology_evidence(self):
        chunks = [
            Chunk(
                "topology",
                "In the non-roaming architecture, the UE connects through the NG-RAN; "
                "N1 connects the UE and AMF, N2 connects the NG-RAN and AMF, and N3 "
                "connects the NG-RAN and UPF.",
                "23.501", "Architecture", 18, "18.1.0", "4.2.3",
                "Non-roaming reference architecture", None,
            ),
            Chunk(
                "planes",
                "The AMF and SMF are control-plane network functions, while the UPF "
                "supports the user plane.",
                "23.501", "Architecture", 18, "18.1.0", "4.2.3",
                "Non-roaming reference architecture", None,
            ),
        ]
        answer = RAGPipeline(chunks).answer("What is non-roaming architecture?", release=18)
        self.assertFalse(answer.refused)
        self.assertIn("N1 connects", answer.text)
        self.assertIn("UPF", answer.text)


if __name__ == "__main__":
    unittest.main()
