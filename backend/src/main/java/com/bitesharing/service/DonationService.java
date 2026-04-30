package com.bitesharing.service;

import com.bitesharing.dto.FreshnessMlPredictResponse;
import com.bitesharing.model.Donation;
import com.bitesharing.model.PointsHistory;
import com.bitesharing.model.User;
import com.bitesharing.repository.DonationRepository;
import com.bitesharing.repository.UserRepository;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.LocalDateTime;
import java.util.List;
import java.util.Locale;

@Service
@RequiredArgsConstructor
@Slf4j
public class DonationService {

    private final DonationRepository donationRepository;
    private final UserRepository userRepository;
    private final GamificationService gamificationService;
    private final FreshnessMlClientService freshnessMlClientService;

    @Value("${file.upload.dir:./uploads}")
    private String uploadDir;

    @Value("${freshness.publish.require-successful-ml:false}")
    private boolean requireSuccessfulMl;

    @Transactional
    public Donation createDonation(Donation donation, Long donorId) {
        User donor = userRepository.findById(donorId)
                .orElseThrow(() -> new RuntimeException("Donor not found"));

        if (donation.getMlPolicyOverrideReason() != null) {
            String trimmed = donation.getMlPolicyOverrideReason().trim();
            donation.setMlPolicyOverrideReason(trimmed.isEmpty() ? null : trimmed);
        }

        donation.setDonor(donor);
        donation.setStatus(Donation.DonationStatus.PENDING);

        applyServerSideFreshness(donation);
        enforceMlConsumptionSafety(donation);

        Donation savedDonation = donationRepository.save(donation);

        gamificationService.addPoints(donorId, 10, "Created food donation: " + donation.getFoodName(),
                PointsHistory.RelatedEntityType.DONATION, savedDonation.getId());

        return savedDonation;
    }

    /**
     * Re-run CNN on the uploaded image stored under {@code file.upload.dir} so stored {@code ml*} fields
     * match the server (cannot be spoofed from the browser).
     */
    private void applyServerSideFreshness(Donation donation) {
        String filename = extractUploadedFilename(donation.getPhotoUrl());
        if (filename == null) {
            return;
        }
        Path base = Paths.get(uploadDir).toAbsolutePath().normalize();
        Path file = base.resolve(filename).normalize();
        if (!file.startsWith(base)) {
            log.warn("Rejected photo path outside upload dir: {}", filename);
            if (requireSuccessfulMl) {
                throw new RuntimeException("Invalid photo path for server AI check.");
            }
            return;
        }
        if (!Files.isRegularFile(file)) {
            log.warn("Photo file not found for server AI: {}", file);
            clearMlFields(donation);
            if (requireSuccessfulMl) {
                throw new RuntimeException(
                        "Photo file not found on server; cannot run AI. Upload again or set freshness.publish.require-successful-ml=false.");
            }
            return;
        }
        try {
            byte[] bytes = Files.readAllBytes(file);
            FreshnessMlPredictResponse r = freshnessMlClientService.predictBytes(bytes, filename);
            donation.setMlFreshnessStatus(r.getStatus());
            donation.setMlFreshnessConfidence(r.getConfidence());
            donation.setMlFreshnessMessage(r.getMessage());
            donation.setMlEstimatedExpiryHours(r.getEstimatedExpiryHours());
            log.info("Server-side ML for donation photo {}: {} ({})", filename, r.getStatus(), r.getConfidence());
        } catch (Exception e) {
            log.warn("Server-side freshness ML failed: {}", e.getMessage());
            clearMlFields(donation);
            if (requireSuccessfulMl) {
                throw new RuntimeException("Server AI freshness check failed: " + e.getMessage());
            }
        }
    }

    private static void clearMlFields(Donation donation) {
        donation.setMlFreshnessStatus(null);
        donation.setMlFreshnessConfidence(null);
        donation.setMlFreshnessMessage(null);
        donation.setMlEstimatedExpiryHours(null);
    }

    /**
     * Block listing clearly rotten food as human/dog consumption unless an audit reason is given or type is COMPOST.
     */
    private void enforceMlConsumptionSafety(Donation donation) {
        if (donation.getMlFreshnessStatus() == null) {
            return;
        }
        if (!"ROTTEN".equalsIgnoreCase(donation.getMlFreshnessStatus())) {
            return;
        }
        Double c = donation.getMlFreshnessConfidence();
        if (c == null || c < 0.6) {
            return;
        }
        Donation.DonationType t = donation.getDonationType();
        if (t != Donation.DonationType.HUMAN && t != Donation.DonationType.DOG) {
            return;
        }
        String reason = donation.getMlPolicyOverrideReason();
        if (reason == null || reason.length() < 15) {
            throw new RuntimeException(
                    "ML_SAFETY_BLOCK: Server AI classifies this photo as ROTTEN with high confidence. "
                            + "Change donation type to COMPOST, or set mlPolicyOverrideReason (min 15 characters) "
                            + "confirming you accept responsibility for listing as "
                            + t.name().toLowerCase(Locale.ROOT) + " consumption.");
        }
    }

    /**
     * Accepts URLs like {@code http://host:8080/api/files/uuid.jpg} or {@code /api/files/uuid.jpg}.
     */
    private String extractUploadedFilename(String photoUrl) {
        if (photoUrl == null || photoUrl.isBlank()) {
            return null;
        }
        if (!photoUrl.contains("/api/files/")) {
            return null;
        }
        int idx = photoUrl.lastIndexOf('/');
        if (idx < 0 || idx >= photoUrl.length() - 1) {
            return null;
        }
        String name = photoUrl.substring(idx + 1);
        int q = name.indexOf('?');
        if (q > 0) {
            name = name.substring(0, q);
        }
        if (!name.matches("[a-zA-Z0-9._-]+")) {
            return null;
        }
        return name;
    }

    public List<Donation> getAllDonations() {
        return donationRepository.findAll();
    }

    public List<Donation> getDonationsByDonor(Long donorId) {
        return donationRepository.findByDonorId(donorId);
    }

    public List<Donation> getDonationsByType(Donation.DonationType type) {
        return donationRepository.findByDonationType(type);
    }

    public List<Donation> getAvailableDonations(Donation.DonationType type) {
        return donationRepository.findByDonationTypeAndStatus(type, Donation.DonationStatus.PENDING);
    }

    public Donation getDonationById(Long id) {
        return donationRepository.findById(id)
                .orElseThrow(() -> new RuntimeException("Donation not found"));
    }

    @Transactional
    public Donation updateDonationStatus(Long id, Donation.DonationStatus status) {
        Donation donation = getDonationById(id);
        donation.setStatus(status);
        return donationRepository.save(donation);
    }

    @Transactional
    public void checkAndMarkExpiredDonations() {
        LocalDateTime now = LocalDateTime.now();
        List<Donation> expiredDonations = donationRepository.findByStatusAndExpiryDateBefore(
                Donation.DonationStatus.PENDING, now);
        expiredDonations.forEach(donation -> {
            donation.setStatus(Donation.DonationStatus.EXPIRED);
            donationRepository.save(donation);
        });
    }
}
