/* -----------------------------------------------------------------------------
The copyright in this software is being made available under the Clear BSD
License, included below. No patent rights, trademark rights and/or 
other Intellectual Property Rights other than the copyrights concerning 
the Software are granted under this license.

The Clear BSD License

Copyright (c) 2018-2026, Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The VVdeC Authors.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted (subject to the limitations in the disclaimer below) provided that
the following conditions are met:

     * Redistributions of source code must retain the above copyright notice,
     this list of conditions and the following disclaimer.

     * Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.

     * Neither the name of the copyright holder nor the names of its
     contributors may be used to endorse or promote products derived from this
     software without specific prior written permission.

NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.


------------------------------------------------------------------------------------------- */

/** \file     DecLib.h
    \brief    decoder class (header)
*/

#pragma once

#include "PicListManager.h"
#include "DecLibParser.h"
#include "DecLibRecon.h"

#include "CommonLib/CommonDef.h"
#include "CommonLib/Picture.h"

#include "Utilities/ThreadPool.h"
#if VVDEC_VULKAN
#  include "VulkanLib/GpuHandOver.h"
#endif

namespace vvdec
{

// ====================================================================================================================
// Class definition
// ====================================================================================================================

/// decoder wrapper class
class DecLib
{
  PicListManager           m_picListManager;
  DecLibParser             m_decLibParser{ *this, m_picListManager };
  std::list<DecLibRecon>   m_decLibRecon{ 2 };

  std::unique_ptr<ThreadPool> m_decodeThreadPool;

  unsigned int m_parseFrameDelay = 0;

  int         m_decodedPictureHashSEIEnabled   = 0;   ///< Checksum(3)/CRC(2)/MD5(1)/disable(0) acting on decoded picture hash SEI message
  uint32_t    m_numberOfChecksumErrorsDetected = 0;
  std::string m_sDecoderCapabilities;

  int  m_iMaxTemporalLayer  = -1;
  bool m_checkMissingOutput = false;

  std::vector<NalUnitType> m_pictureUnitNals;
  std::list<InputNALUnit>  m_pictureSeiNalus;

#if VVDEC_VULKAN
  gpu::Context*            m_gpu = nullptr;   // the Vulkan device, when the pictures are reconstructed on the GPU
  UserAllocator            m_gpuAllocator;    // the picture buffers then: host memory the GPU reaches
  size_t                   m_reconInTurn = 0; // the reconstruction instances the pictures take in turn (fewer for small pictures)
  std::unique_ptr<gpu::SharedReconBuffers> m_gpuShared;   // what the reconstruction instances share
  // VVDEC_GPU_PARSE=2: the GPU's parse of the pictures ahead of their reconstruction, and the planes of the pictures
  // it parses, which they have only once their work goes to the GPU
  std::unique_ptr<gpu::ParseService> m_gpuParseService;
  std::unique_ptr<gpu::PlanePool>    m_gpuPlanes;
  // The hand-over (setHandOver): the pictures' copies into another Vulkan device's buffers
  std::unique_ptr<gpu::HandOver>     m_handOver;
#endif

public:
  DecLib();
  ~DecLib() = default;

  void create( int numDecThreads, int parserFrameDelay, const UserAllocator& userAllocator, ErrHandlingFlags errHandlingFlags, bool useGpu = false );
  void destroy();

  const char* getDecoderCapabilities() const { return m_sDecoderCapabilities.c_str(); }

  void     setMaxTemporalLayer( int layer ) { m_iMaxTemporalLayer = layer; }

  Picture* decode( InputNALUnit& nalu );
  Picture* flushPic();
  void     releasePicture   ( Picture* pcPic ) { m_picListManager.releasePicture( pcPic ); }   // notify the decoder-lib that the picture buffers can be reused

  void     setDecodedSEIMessageOutputStream( std::ostream* pOpStream ) { m_decLibParser.setDecodedSEIMessageOutputStream( pOpStream ); }
  void     setDecodedPictureHashSEIEnabled( int enabled ) { m_decodedPictureHashSEIEnabled = enabled; }
  void     setFilmGrainSeedEnabled( bool enabled ) { m_decLibParser.setFilmGrainSeedEnabled( enabled ); }
  uint32_t getNumberOfChecksumErrorsDetected() const { return m_numberOfChecksumErrorsDetected; }
  void     checkPictureHashSEI( Picture* pcPic );
  // Readies the picture for its output: with the GPU's parse, its planes filled from its twins (its download), and the
  // downloads of the next pictures to output started
  void     prepareOutput( Picture* pcPic );

  void     checkNalUnitConstraints( uint32_t naluType );
  void     checkSeiInPictureUnit();
  void     resetPictureSeiNalus();
  void     checkAPSInPictureUnit();
  void     resetPictureUnitNals() { m_pictureUnitNals.clear(); }


  ThreadPool& getThreadPool() { return *m_decodeThreadPool; }
#if VVDEC_VULKAN
  gpu::Context* gpu() const { return m_gpu; }   // null when the pictures are reconstructed on the CPU
  // The hand-over (gpu::HandOver): a picture the GPU parses is not downloaded when it is output; its twins hold
  // it until the application gives it back, and handOver() packs it into buffers another device imported. Only with
  // the GPU's parse (its PlanePool keeps the twins until then) on a device that can hand over. False when not.
  bool            setHandOver();
  gpu::HandOver*  handOver() const { return m_handOver.get(); }
  gpu::PlanePool* gpuPlanes() const { return m_gpuPlanes.get(); }
#endif

private:
  void     reconPicture( Picture* pcPic );
#if VVDEC_VULKAN
  // Prints, when the decoder closes, which passes ran on the GPU and the totals of the GPU parse's and the GPU front
  // end's checks. parseAhead: the stats of the GPU's parse ahead (VVDEC_GPU_PARSE=2), when parseAheadOn.
  void     reportGpuStatistics( bool parseAheadOn, const gpu::ParseStats& parseAhead ) const;
#endif
#if JVET_R0270
  int      finishPicture    ( Picture* pcPic, MsgLevel msgl = NOTICE, bool associatedWithNewClvs );
#else
  int      finishPicture    ( Picture* pcPic, MsgLevel msgl = NOTICE );
#endif
  Picture* getNextOutputPic ( bool bFlush = false );
  void     blockAndFinishPictures( Picture* pcPic = nullptr );   // iterate over DecLibRecon instances and wait to finish picture(s)
  void     sanitizeBrokenPicture( Picture* pcParsedPic );
  void     xCheckNalUnitConstraintFlags( const ConstraintInfo *cInfo, uint32_t naluType );
};

}
